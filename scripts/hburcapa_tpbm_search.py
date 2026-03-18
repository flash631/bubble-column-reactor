#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_BULK_HOLDUP = 0.0034470119448778464
UG_MPS = 0.002
GRAVITY = 9.81
RHO_L = 1000.0
RHO_G = 1.2
SIGMA = 0.07


@dataclass(frozen=True)
class HyperPrior:
    prior_median_center_m: float = 0.0039
    prior_median_sigma_m: float = 0.00018
    prior_gsd_center: float = 1.14
    prior_gsd_sigma: float = 0.025
    breakup_center: float = 0.78
    breakup_ln_sigma: float = 0.18
    coalescence_center: float = 1.25
    coalescence_ln_sigma: float = 0.16
    lift_center: float = 0.09
    lift_sigma: float = 0.015
    td_center: float = 0.80
    td_sigma: float = 0.05
    source_core_center: float = 0.34
    source_core_sigma: float = 0.05
    source_edge_center: float = 0.70
    source_edge_sigma: float = 0.12
    source_skew_center: float = 0.00
    source_skew_sigma: float = 0.08
    distributor_geometry: str = "reduced multi-source rectangular distributor surrogate, d_h = 0.20 mm"
    benchmark_context: str = "very-low-superficial-gas rectangular column benchmark at Ug = 0.002 m/s"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def normal_logpdf(value: float, center: float, sigma: float) -> float:
    variance = sigma**2
    return -0.5 * ((value - center) ** 2) / max(variance, 1.0e-18) - math.log(max(sigma, 1.0e-18) * math.sqrt(2.0 * math.pi))


def lognormal_logpdf(value: float, center: float, ln_sigma: float) -> float:
    if value <= 0.0:
        return -1.0e9
    mu = math.log(center)
    return -0.5 * ((math.log(value) - mu) ** 2) / max(ln_sigma**2, 1.0e-18) - math.log(value * ln_sigma * math.sqrt(2.0 * math.pi))


def d32_from_lognormal(median_m: float, gsd: float) -> float:
    sigma_ln = math.log(max(gsd, 1.0 + 1.0e-9))
    return median_m * math.exp(2.5 * sigma_ln**2)


def aspect_ratio_proxy(diameter_m: float) -> float:
    eotvos = max(0.0, GRAVITY * (RHO_L - RHO_G) * diameter_m**2 / SIGMA)
    return 1.0 + 0.163 * eotvos**0.757


def slip_velocity_proxy(d32_m: float, lift_coeff: float, td_sigma: float) -> float:
    c_d = 0.63 if d32_m >= 0.0038 else 0.69
    base = math.sqrt(max(1.0e-12, 4.0 * GRAVITY * d32_m / (3.0 * c_d)))
    lift_factor = 1.0 + 0.025 * (0.10 - lift_coeff) / 0.02
    td_factor = 1.0 + 0.020 * (0.85 - td_sigma) / 0.05
    return max(1.0e-4, base * lift_factor * td_factor)


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def weighted_quantile(values: list[float], weights: list[float], quantile: float) -> float:
    if not values:
        return math.nan
    array = np.array(values, dtype=float)
    w = np.array(weights, dtype=float)
    order = np.argsort(array)
    array = array[order]
    w = w[order]
    cumulative = np.cumsum(w)
    if cumulative[-1] <= 0.0:
        return float(array[len(array) // 2])
    target = quantile * cumulative[-1]
    return float(array[np.searchsorted(cumulative, target, side="left")])


def candidate_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    return math.sqrt(
        ((a["prior_median_m"] - b["prior_median_m"]) / 0.0002) ** 2
        + ((a["prior_gsd"] - b["prior_gsd"]) / 0.03) ** 2
        + ((a["breakup_multiplier"] - b["breakup_multiplier"]) / 0.08) ** 2
        + ((a["coalescence_multiplier"] - b["coalescence_multiplier"]) / 0.08) ** 2
        + ((a["lift_coeff"] - b["lift_coeff"]) / 0.02) ** 2
        + ((a["td_sigma"] - b["td_sigma"]) / 0.05) ** 2
        + ((a["source_core_fraction"] - b["source_core_fraction"]) / 0.05) ** 2
        + ((a["source_edge_ratio"] - b["source_edge_ratio"]) / 0.12) ** 2
        + ((a["source_skew"] - b["source_skew"]) / 0.08) ** 2
    )


def actual_direct_score(analysis: dict[str, Any]) -> float:
    return (
        0.50 * float(analysis["bulk_holdup"]["relative_error"])
        + 0.30 * float(analysis["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"])
        + 0.20 * float(analysis["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"])
    )


def actual_pressure_term(analysis: dict[str, Any]) -> float:
    if not analysis.get("feasibility_gate", {}).get("pressure_usable", False):
        return 0.0
    anchor = float(analysis["dynamic_observables"]["anchor"]["pressure_uncertainty_scaled_error"])
    direct = actual_direct_score(analysis)
    return min(anchor, 0.10 * direct)


def surrogate_metrics(candidate: dict[str, Any], hyper: HyperPrior) -> dict[str, Any]:
    d32_prior = d32_from_lognormal(candidate["prior_median_m"], candidate["prior_gsd"])
    transport_factor = (candidate["coalescence_multiplier"] / candidate["breakup_multiplier"]) ** 0.22
    d32_proxy = clamp(d32_prior * transport_factor, 0.0034, 0.0048)
    slip_proxy = slip_velocity_proxy(d32_proxy, candidate["lift_coeff"], candidate["td_sigma"])
    source_spread_relief = (
        0.28 * (candidate["source_core_fraction"] - hyper.source_core_center)
        + 0.22 * (candidate["source_edge_ratio"] - hyper.source_edge_center)
        - 0.12 * abs(candidate["source_skew"] - hyper.source_skew_center)
    )
    bulk_proxy = (UG_MPS / max(slip_proxy, 1.0e-6)) * (1.0 - source_spread_relief)
    bulk_proxy = clamp(bulk_proxy, 0.0042, 0.0118)
    bulk_rel = abs(bulk_proxy - BENCHMARK_BULK_HOLDUP) / BENCHMARK_BULK_HOLDUP

    gas_ipe = clamp(
        0.54
        + 460.0 * abs(d32_proxy - 0.00402)
        + 1.8 * abs(candidate["lift_coeff"] - 0.09)
        + 1.4 * abs(candidate["td_sigma"] - 0.80)
        + 2.0 * abs(candidate["prior_gsd"] - 1.14)
        - 0.22 * (candidate["source_edge_ratio"] - hyper.source_edge_center)
        - 0.16 * (candidate["source_core_fraction"] - hyper.source_core_center)
        + 0.12 * abs(candidate["source_skew"]),
        0.45,
        1.20,
    )
    velocity_ipe = clamp(
        1.38
        + 380.0 * max(0.0, d32_proxy - 0.00410)
        + 210.0 * max(0.0, 0.00390 - d32_proxy)
        - 9.0 * (0.09 - candidate["lift_coeff"])
        - 6.0 * (0.80 - candidate["td_sigma"])
        + 1.5 * abs(candidate["prior_gsd"] - 1.14),
        0.90,
        2.10,
    )
    velocity_ipe = clamp(
        velocity_ipe
        - 0.18 * (candidate["source_edge_ratio"] - hyper.source_edge_center)
        - 0.10 * (candidate["source_core_fraction"] - hyper.source_core_center)
        + 0.10 * abs(candidate["source_skew"]),
        0.90,
        2.10,
    )
    stationarity_proxy = clamp(
        0.010
        + 12.0 * max(0.0, d32_proxy - 0.00430)
        + 0.15 * max(0.0, candidate["prior_gsd"] - 1.16)
        + 0.05 * max(0.0, candidate["td_sigma"] - 0.90)
        + 0.06 * abs(candidate["source_skew"]),
        0.005,
        0.12,
    )
    pressure_proxy = clamp(
        5.8
        - 0.35 * (candidate["td_sigma"] - 0.80) / 0.02
        + 0.20 * abs(candidate["lift_coeff"] - 0.09) / 0.01,
        4.5,
        7.5,
    )
    prior_log_weight = (
        normal_logpdf(candidate["prior_median_m"], hyper.prior_median_center_m, hyper.prior_median_sigma_m)
        + normal_logpdf(candidate["prior_gsd"], hyper.prior_gsd_center, hyper.prior_gsd_sigma)
        + lognormal_logpdf(candidate["breakup_multiplier"], hyper.breakup_center, hyper.breakup_ln_sigma)
        + lognormal_logpdf(candidate["coalescence_multiplier"], hyper.coalescence_center, hyper.coalescence_ln_sigma)
        + normal_logpdf(candidate["lift_coeff"], hyper.lift_center, hyper.lift_sigma)
        + normal_logpdf(candidate["td_sigma"], hyper.td_center, hyper.td_sigma)
        + normal_logpdf(candidate["source_core_fraction"], hyper.source_core_center, hyper.source_core_sigma)
        + normal_logpdf(candidate["source_edge_ratio"], hyper.source_edge_center, hyper.source_edge_sigma)
        + normal_logpdf(candidate["source_skew"], hyper.source_skew_center, hyper.source_skew_sigma)
    )
    direct_score = 0.50 * bulk_rel + 0.30 * gas_ipe + 0.20 * velocity_ipe
    gate_proxy = stationarity_proxy <= 0.05 and d32_proxy <= 0.00465
    return {
        "d32_proxy_m": d32_proxy,
        "slip_velocity_proxy_m_per_s": slip_proxy,
        "bulk_holdup_proxy": bulk_proxy,
        "bulk_relative_error_proxy": bulk_rel,
        "gas_ipe_proxy": gas_ipe,
        "velocity_ipe_proxy": velocity_ipe,
        "stationarity_proxy": stationarity_proxy,
        "pressure_proxy": pressure_proxy,
        "bulk_bias_proxy": bulk_proxy - BENCHMARK_BULK_HOLDUP,
        "prior_log_weight": prior_log_weight,
        "direct_score_proxy": direct_score,
        "surrogate_log_posterior": prior_log_weight - 0.90 * direct_score - 1.5 * stationarity_proxy,
        "proxy_gate_pass": gate_proxy,
        "proxy_notes": (
            "bulk proxy from slip balance, source-map relief, and profile-shape trends calibrated around the "
            "retained distributor-informed TPBM winner; posterior remains surrogate-assisted until expensive "
            "CFD confirmation is available"
        ),
    }


def build_candidate_grid(hyper: HyperPrior) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for prior_median_m in (0.00390, 0.00400):
        for prior_gsd in (1.10, 1.14, 1.18):
            for breakup_multiplier in (0.74, 0.78):
                for coalescence_multiplier in (1.20, 1.25):
                    for lift_coeff in (0.08, 0.09):
                        for td_sigma in (0.75, 0.80):
                            for source_core_fraction in (0.30, 0.36):
                                for source_edge_ratio in (0.58, 0.74):
                                    for source_skew in (0.00, 0.08):
                                        candidates.append(
                                            {
                                                "candidate_id": (
                                                    f"hbdi_pm{1000.0 * prior_median_m:.2f}_gsd{prior_gsd:.2f}_"
                                                    f"b{breakup_multiplier:.2f}_c{coalescence_multiplier:.2f}_"
                                                    f"cl{lift_coeff:.2f}_td{td_sigma:.2f}_"
                                                    f"core{source_core_fraction:.2f}_edge{source_edge_ratio:.2f}_"
                                                    f"skew{source_skew:.2f}"
                                                ),
                                                "prior_median_m": prior_median_m,
                                                "prior_gsd": prior_gsd,
                                                "breakup_multiplier": breakup_multiplier,
                                                "coalescence_multiplier": coalescence_multiplier,
                                                "lift_coeff": lift_coeff,
                                                "td_sigma": td_sigma,
                                                "source_core_fraction": source_core_fraction,
                                                "source_edge_ratio": source_edge_ratio,
                                                "source_skew": source_skew,
                                                "spanwise_cells": 2,
                                                "phase_mode": "pbm_transport",
                                            }
                                        )
    for candidate in candidates:
        candidate.update(surrogate_metrics(candidate, hyper))
    candidates.sort(key=lambda item: item["surrogate_log_posterior"], reverse=True)
    return candidates


def shortlist_candidates(candidates: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        if not candidate["proxy_gate_pass"]:
            continue
        if not selected:
            selected.append(candidate)
            continue
        if len(selected) >= count:
            break
        if min(candidate_distance(candidate, keep) for keep in selected) >= 1.35:
            selected.append(candidate)
    return selected[:count]


def encode_actual_candidate(
    candidate_id: str,
    analysis: dict[str, Any],
    hyper: HyperPrior,
) -> dict[str, Any]:
    pbm = analysis["population_balance"]
    distributor = analysis.get("distributor_model", {})
    candidate = {
        "candidate_id": candidate_id,
        "prior_median_m": float(pbm["prior_median_m"]),
        "prior_gsd": float(pbm["prior_geometric_standard_deviation"]),
        "breakup_multiplier": float(pbm["breakup_efficiency_multiplier"]),
        "coalescence_multiplier": float(pbm["coalescence_efficiency_multiplier"]),
        "lift_coeff": float(analysis["lift_coefficients"][0]),
        "td_sigma": float(analysis["turbulent_dispersion_sigmas"][0]),
        "source_core_fraction": float(distributor.get("effective_core_fraction", hyper.source_core_center)),
        "source_edge_ratio": float(distributor.get("edge_to_core_velocity_ratio", hyper.source_edge_center)),
        "source_skew": float(distributor.get("left_right_skew", hyper.source_skew_center)),
        "spanwise_cells": int(analysis["mesh_cells"][2]),
        "phase_mode": str(analysis["phase_mode"]),
    }
    proxy = surrogate_metrics(candidate, hyper)
    candidate.update(proxy)
    return candidate


def scalar_loglike(residual: float, noise_sigma: float, bias_mean: float, bias_sigma: float) -> float:
    variance = max(noise_sigma**2 + bias_sigma**2, 1.0e-18)
    return -0.5 * ((residual - bias_mean) ** 2) / variance - 0.5 * math.log(2.0 * math.pi * variance)


def predictive_checks_from_analysis(analysis: dict[str, Any]) -> dict[str, Any]:
    gas_profile = analysis["profiles"]["gas_holdup_z0p25"]
    velocity_profile = analysis["profiles"]["liquid_velocity_z0p25"]
    gas_residual = np.abs(np.array(gas_profile["mean"], dtype=float) - np.array(gas_profile["reference"], dtype=float))
    velocity_residual = np.abs(np.array(velocity_profile["mean"], dtype=float) - np.array(velocity_profile["reference"], dtype=float))
    gas_band = np.array(gas_profile["uncertainty_total"], dtype=float)
    velocity_band = np.array(velocity_profile["uncertainty_total"], dtype=float)
    bulk_within = abs(float(analysis["bulk_holdup"]["mean"]) - float(analysis["bulk_holdup"]["reference_value"])) <= float(
        analysis["bulk_holdup"]["uncertainty_total"]
    )
    gas_coverage = float(np.mean(gas_residual <= gas_band))
    velocity_coverage = float(np.mean(velocity_residual <= velocity_band))
    direct_pass = bulk_within and gas_coverage >= 0.50 and velocity_coverage >= 0.50
    return {
        "bulk_within_uncertainty_band": bulk_within,
        "gas_profile_pointwise_coverage": gas_coverage,
        "velocity_profile_pointwise_coverage": velocity_coverage,
        "direct_observables_all_pass": direct_pass,
        "where_model_fails": [
            name
            for name, passed in (
                ("corrected bulk holdup", bulk_within),
                ("gas-holdup profile", gas_coverage >= 0.50),
                ("liquid-velocity profile", velocity_coverage >= 0.50),
            )
            if not passed
        ],
    }


def build_discrepancy_model(actual_analyses: list[dict[str, Any]]) -> dict[str, Any]:
    bulk_residuals = [
        float(item["bulk_holdup"]["mean"]) - float(item["bulk_holdup"]["reference_value"])
        for item in actual_analyses
        if item.get("feasibility_gate", {}).get("admissible", False)
    ]
    gas_ipes = [
        float(item["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"])
        for item in actual_analyses
        if item.get("feasibility_gate", {}).get("admissible", False)
    ]
    velocity_ipes = [
        float(item["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"])
        for item in actual_analyses
        if item.get("feasibility_gate", {}).get("admissible", False)
    ]
    pressure_errors = [
        float(item["dynamic_observables"]["anchor"]["pressure_anchor_error"])
        for item in actual_analyses
        if item.get("feasibility_gate", {}).get("pressure_usable", False)
    ]

    def mean_and_sigma(values: list[float], fallback_sigma: float) -> tuple[float, float]:
        if not values:
            return 0.0, fallback_sigma
        if len(values) == 1:
            return float(values[0]), max(fallback_sigma, 0.15 * abs(float(values[0])))
        return float(np.mean(values)), max(fallback_sigma, float(np.std(values, ddof=1)))

    bulk_mean, bulk_sigma = mean_and_sigma(bulk_residuals, 5.0e-4)
    gas_mean, gas_sigma = mean_and_sigma(gas_ipes, 0.05)
    velocity_mean, velocity_sigma = mean_and_sigma(velocity_ipes, 0.08)
    pressure_mean, pressure_sigma = mean_and_sigma(pressure_errors, 0.12)
    return {
        "bulk": {"bias_mean": bulk_mean, "bias_sigma": bulk_sigma},
        "gas_profile": {"bias_mean": gas_mean, "bias_sigma": gas_sigma},
        "velocity_profile": {"bias_mean": velocity_mean, "bias_sigma": velocity_sigma},
        "pressure_latent": {"bias_mean": pressure_mean, "bias_sigma": pressure_sigma},
    }


def actual_likelihood_terms(analysis: dict[str, Any], discrepancy_model: dict[str, Any]) -> dict[str, float]:
    bulk_residual = float(analysis["bulk_holdup"]["mean"]) - float(analysis["bulk_holdup"]["reference_value"])
    bulk_noise = max(float(analysis["bulk_holdup"]["uncertainty_total"]), 1.0e-6)
    gas_ipe = float(analysis["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"])
    velocity_ipe = float(analysis["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"])
    gas_noise = max(0.05, 0.25 * gas_ipe)
    velocity_noise = max(0.08, 0.20 * velocity_ipe)
    pressure_error = float(analysis["dynamic_observables"]["anchor"]["pressure_anchor_error"])
    pressure_noise = 0.12
    bulk_ll = scalar_loglike(
        bulk_residual,
        bulk_noise,
        discrepancy_model["bulk"]["bias_mean"],
        discrepancy_model["bulk"]["bias_sigma"],
    )
    gas_ll = scalar_loglike(
        gas_ipe,
        gas_noise,
        discrepancy_model["gas_profile"]["bias_mean"],
        discrepancy_model["gas_profile"]["bias_sigma"],
    )
    velocity_ll = scalar_loglike(
        velocity_ipe,
        velocity_noise,
        discrepancy_model["velocity_profile"]["bias_mean"],
        discrepancy_model["velocity_profile"]["bias_sigma"],
    )
    pressure_ll = 0.0
    if analysis.get("feasibility_gate", {}).get("pressure_usable", False):
        pressure_ll = 0.20 * scalar_loglike(
            pressure_error,
            pressure_noise,
            discrepancy_model["pressure_latent"]["bias_mean"],
            discrepancy_model["pressure_latent"]["bias_sigma"],
        )
    return {
        "bulk": bulk_ll,
        "gas_profile": gas_ll,
        "velocity_profile": velocity_ll,
        "pressure_latent": pressure_ll,
        "total": bulk_ll + gas_ll + velocity_ll + pressure_ll,
    }


def surrogate_likelihood_terms(candidate: dict[str, Any], discrepancy_model: dict[str, Any]) -> dict[str, float]:
    bulk_residual = float(candidate["bulk_holdup_proxy"]) - BENCHMARK_BULK_HOLDUP
    bulk_ll = scalar_loglike(
        bulk_residual,
        6.0e-4,
        discrepancy_model["bulk"]["bias_mean"],
        discrepancy_model["bulk"]["bias_sigma"],
    )
    gas_ll = scalar_loglike(
        float(candidate["gas_ipe_proxy"]),
        0.08,
        discrepancy_model["gas_profile"]["bias_mean"],
        discrepancy_model["gas_profile"]["bias_sigma"],
    )
    velocity_ll = scalar_loglike(
        float(candidate["velocity_ipe_proxy"]),
        0.12,
        discrepancy_model["velocity_profile"]["bias_mean"],
        discrepancy_model["velocity_profile"]["bias_sigma"],
    )
    pressure_ll = 0.10 * scalar_loglike(
        float(candidate["pressure_proxy"]) / 10.0,
        0.08,
        discrepancy_model["pressure_latent"]["bias_mean"],
        discrepancy_model["pressure_latent"]["bias_sigma"],
    )
    return {
        "bulk": bulk_ll,
        "gas_profile": gas_ll,
        "velocity_profile": velocity_ll,
        "pressure_latent": pressure_ll,
        "total": bulk_ll + gas_ll + velocity_ll + pressure_ll,
    }


def run_candidate(
    run_index: int,
    candidate: dict[str, Any],
    run_script: Path,
) -> dict[str, Any]:
    print(
        f"[HB-URCAPA] launching candidate C{run_index}: {candidate['candidate_id']} "
        f"(pm={1000.0 * candidate['prior_median_m']:.2f} mm, gsd={candidate['prior_gsd']:.2f}, "
        f"b={candidate['breakup_multiplier']:.2f}, c={candidate['coalescence_multiplier']:.2f}, "
        f"Cl={candidate['lift_coeff']:.2f}, td={candidate['td_sigma']:.2f}, "
        f"core={candidate['source_core_fraction']:.2f}, edge={candidate['source_edge_ratio']:.2f}, "
        f"skew={candidate['source_skew']:.2f})",
        flush=True,
    )
    env = os.environ.copy()
    env.update(
        {
            "RUN_PREFIX": f"hbdi_tpbm_c{run_index}",
            "CASE_KIND": "novel",
            "METHOD_LABEL": (
                f"Bias-aware distributor-informed HB-URCAPA-TPBM candidate C{run_index} "
                f"(pm={1000.0 * candidate['prior_median_m']:.2f} mm, "
                f"b={candidate['breakup_multiplier']:.2f}, c={candidate['coalescence_multiplier']:.2f}, "
                f"Cl={candidate['lift_coeff']:.2f}, td={candidate['td_sigma']:.2f}, "
                f"core={candidate['source_core_fraction']:.2f}, edge={candidate['source_edge_ratio']:.2f}, "
                f"skew={candidate['source_skew']:.2f})"
            ),
            "PBM_PRIOR_MEDIAN_M": f"{candidate['prior_median_m']:.8f}",
            "PBM_PRIOR_GEO_SIGMA": f"{candidate['prior_gsd']:.4f}",
            "PBM_BREAKUP_EFFICIENCY_MULTIPLIER": f"{candidate['breakup_multiplier']:.4f}",
            "PBM_COALESCENCE_EFFICIENCY_MULTIPLIER": f"{candidate['coalescence_multiplier']:.4f}",
            "LIFT_COEFF": f"{candidate['lift_coeff']:.4f}",
            "TD_SIGMA": f"{candidate['td_sigma']:.4f}",
            "DISTRIBUTOR_SOURCE_MODE": "reduced_multi_source",
            "SOURCE_CORE_FRACTION": f"{candidate['source_core_fraction']:.4f}",
            "SOURCE_EDGE_RATIO": f"{candidate['source_edge_ratio']:.4f}",
            "SOURCE_SKEW": f"{candidate['source_skew']:.4f}",
            "FIELD_WRITE_INTERVAL_S": "0.50",
            "HOLDUP_WRITE_INTERVAL_S": "0.25",
            "AVG_START_S": "10",
            "AVG_END_S": "15",
            "END_TIME_S": "20",
            "WRITE_INTERVAL_S": "3",
            "TARGET_MAX_CO": "0.25",
            "TIME_STEP_SCHEDULE": "1.0:0.0010,6.0:0.0025,20.0:0.0035",
        }
    )
    completed = subprocess.run(
        ["bash", str(run_script)],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    run_id = completed.stdout.strip().splitlines()[-1]
    analysis_path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_analysis.json"
    analysis = load_json(analysis_path)
    print(
        f"[HB-URCAPA] completed candidate C{run_index}: run_id={run_id}, "
        f"gate={analysis['feasibility_gate']['admissible']}, "
        f"score={float(analysis['final_ranking_score']):.4f}",
        flush=True,
    )
    return {
        "candidate_id": candidate["candidate_id"],
        "run_id": run_id,
        "analysis_path": str(analysis_path.relative_to(PROJECT_ROOT)),
        "method_label": analysis.get("method_label", ""),
        "admissible": bool(analysis["feasibility_gate"]["admissible"]),
        "sufficient": bool(analysis["window_sufficiency"]["sufficient_for_ranked_direct_comparison"]),
        "directly_comparable": bool(analysis["score_basis"]["directly_comparable_to_retained_ladder"]),
        "bulk_relative_error": float(analysis["bulk_holdup"]["relative_error"]),
        "gas_ipe": float(analysis["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"]),
        "velocity_ipe": float(analysis["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"]),
        "stationarity_drift": float(analysis["stationarity"]["relative_drift"]),
        "pressure_usable": bool(analysis["feasibility_gate"]["pressure_usable"]),
        "final_ranking_score": float(analysis["final_ranking_score"]),
    }


def evaluate_candidate_state(
    candidate: dict[str, Any],
    actual_lookup: dict[str, dict[str, Any]],
    discrepancy_model: dict[str, Any],
) -> dict[str, Any]:
    state = dict(candidate)
    actual = actual_lookup.get(candidate["candidate_id"])
    if actual is None:
        likelihood_terms = surrogate_likelihood_terms(candidate, discrepancy_model)
        state.update(
            {
                "evaluation_basis": "surrogate",
                "gate_pass": bool(candidate["proxy_gate_pass"]),
                "pressure_usable": True,
                "bulk_relative_error": float(candidate["bulk_relative_error_proxy"]),
                "gas_ipe": float(candidate["gas_ipe_proxy"]),
                "velocity_ipe": float(candidate["velocity_ipe_proxy"]),
                "stationarity_drift": float(candidate["stationarity_proxy"]),
                "pressure_term": min(float(candidate["pressure_proxy"]), 0.10 * float(candidate["direct_score_proxy"])),
                "direct_score": float(candidate["direct_score_proxy"]),
                "continuity_score": float(candidate["direct_score_proxy"] + min(float(candidate["pressure_proxy"]), 0.10 * float(candidate["direct_score_proxy"]))),
                "likelihood_terms": likelihood_terms,
                "final_score": float(candidate["direct_score_proxy"] + min(float(candidate["pressure_proxy"]), 0.10 * float(candidate["direct_score_proxy"]))),
            }
        )
        return state

    analysis = load_json(PROJECT_ROOT / actual["analysis_path"])
    likelihood_terms = actual_likelihood_terms(analysis, discrepancy_model)
    direct_score = actual_direct_score(analysis)
    pressure_term = actual_pressure_term(analysis)
    gate_pass = (
        bool(actual["admissible"])
        and bool(actual["sufficient"])
        and bool(actual["directly_comparable"])
    )
    state.update(
        {
            "evaluation_basis": "actual_cfd",
            "run_id": actual["run_id"],
            "analysis_path": actual["analysis_path"],
            "gate_pass": gate_pass,
            "pressure_usable": bool(actual["pressure_usable"]),
            "bulk_relative_error": float(actual["bulk_relative_error"]),
            "gas_ipe": float(actual["gas_ipe"]),
            "velocity_ipe": float(actual["velocity_ipe"]),
            "stationarity_drift": float(actual["stationarity_drift"]),
            "pressure_term": pressure_term,
            "continuity_score": float(actual["final_ranking_score"]),
            "direct_score": direct_score,
            "likelihood_terms": likelihood_terms,
            "posterior_predictive_checks": predictive_checks_from_analysis(analysis),
            "final_score": direct_score + pressure_term,
        }
    )
    return state


def posterior_summary(
    candidate_states: list[dict[str, Any]],
    reference_analysis: dict[str, Any],
) -> dict[str, Any]:
    def screening_log_weight(candidate: dict[str, Any]) -> float:
        if not candidate["gate_pass"]:
            return -1.0e12
        if candidate.get("evaluation_basis") == "actual_cfd":
            predictive = candidate.get("posterior_predictive_checks", {})
            gas_coverage = float(predictive.get("gas_profile_pointwise_coverage", 0.0))
            vel_coverage = float(predictive.get("velocity_profile_pointwise_coverage", 0.0))
            direct_failure_penalty = 0.25 * (
                float(not bool(predictive.get("bulk_within_uncertainty_band", False)))
                + max(0.0, 0.50 - gas_coverage)
                + max(0.0, 0.50 - vel_coverage)
            )
            return (
                -float(candidate.get("continuity_score", candidate["final_score"]))
                - 0.50 * abs(float(candidate["stationarity_drift"]))
                - direct_failure_penalty
            )
        return (
            float(candidate["prior_log_weight"])
            - float(candidate["final_score"])
            - 0.50 * abs(float(candidate["stationarity_drift"]))
        )

    log_weights: list[float] = []
    for candidate in candidate_states:
        log_weights.append(screening_log_weight(candidate))
    max_log = max(log_weights)
    weights = [math.exp(value - max_log) if value > -1.0e11 else 0.0 for value in log_weights]
    total = sum(weights)
    if total <= 0.0:
        weights = [1.0 / max(len(weights), 1)] * len(weights)
        total = 1.0
    weights = [value / total for value in weights]
    for candidate, weight in zip(candidate_states, weights):
        candidate["posterior_weight"] = weight

    sorted_candidates = sorted(candidate_states, key=lambda item: item["posterior_weight"], reverse=True)
    actual_candidates = [item for item in sorted_candidates if item["evaluation_basis"] == "actual_cfd"]
    retained_actual_pool = [
        item
        for item in actual_candidates
        if item["gate_pass"]
    ]
    retained_score_winner = min(
        retained_actual_pool,
        key=lambda item: float(item.get("continuity_score", item["final_score"])),
    ) if retained_actual_pool else None
    best_new_actual = next(
        (
            item
            for item in actual_candidates
            if item["candidate_id"] != "seed_current_winner" and not str(item["candidate_id"]).startswith("historical_")
        ),
        None,
    )

    reference = {
        "run_id": reference_analysis["run_id"],
        "bulk_relative_error": float(reference_analysis["bulk_holdup"]["relative_error"]),
        "gas_ipe": float(reference_analysis["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"]),
        "velocity_ipe": float(reference_analysis["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"]),
        "stationarity_drift": float(reference_analysis["stationarity"]["relative_drift"]),
        "final_ranking_score": float(reference_analysis["final_ranking_score"]),
    }

    comparison = None
    if best_new_actual is not None:
        comparison = {
            "best_new_candidate_id": best_new_actual["candidate_id"],
            "best_new_run_id": best_new_actual["run_id"],
            "improves_bulk_relative_error": best_new_actual["bulk_relative_error"] < reference["bulk_relative_error"],
            "improves_gas_ipe": best_new_actual["gas_ipe"] < reference["gas_ipe"],
            "improves_velocity_ipe": best_new_actual["velocity_ipe"] < reference["velocity_ipe"],
            "improves_stationarity": abs(best_new_actual["stationarity_drift"]) < abs(reference["stationarity_drift"]),
            "improves_final_ranking_score": best_new_actual["final_score"] < reference["final_ranking_score"],
        }

    interval_payload = {}
    for key in (
        "prior_median_m",
        "prior_gsd",
        "breakup_multiplier",
        "coalescence_multiplier",
        "lift_coeff",
        "td_sigma",
        "source_core_fraction",
        "source_edge_ratio",
        "source_skew",
    ):
        values = [float(item[key]) for item in candidate_states]
        interval_payload[key] = {
            "q05": weighted_quantile(values, weights, 0.05),
            "q50": weighted_quantile(values, weights, 0.50),
            "q95": weighted_quantile(values, weights, 0.95),
        }
    for key in ("bulk_relative_error", "gas_ipe", "velocity_ipe", "final_score"):
        values = [float(item[key]) for item in candidate_states]
        interval_payload[key] = {
            "q05": weighted_quantile(values, weights, 0.05),
            "q50": weighted_quantile(values, weights, 0.50),
            "q95": weighted_quantile(values, weights, 0.95),
        }

    pareto_pool = [
        item
        for item in actual_candidates
        if item["gate_pass"]
    ]
    pareto_front: list[dict[str, Any]] = []
    for item in pareto_pool:
        dominated = any(
            other["candidate_id"] != item["candidate_id"]
            and other["bulk_relative_error"] <= item["bulk_relative_error"]
            and other["gas_ipe"] <= item["gas_ipe"]
            and other["velocity_ipe"] <= item["velocity_ipe"]
            and (
                other["bulk_relative_error"] < item["bulk_relative_error"]
                or other["gas_ipe"] < item["gas_ipe"]
                or other["velocity_ipe"] < item["velocity_ipe"]
            )
            for other in pareto_pool
        )
        if not dominated:
            pareto_front.append(
                {
                    "candidate_id": item["candidate_id"],
                    "run_id": item.get("run_id"),
                    "bulk_relative_error": item["bulk_relative_error"],
                    "gas_ipe": item["gas_ipe"],
                    "velocity_ipe": item["velocity_ipe"],
                    "continuity_score": item.get("continuity_score", item["final_score"]),
                }
            )

    return {
        "top_candidates": sorted_candidates[:8],
        "credible_intervals": interval_payload,
        "reference_winner": reference,
        "best_new_candidate_comparison": comparison,
        "pareto_front": pareto_front,
        "retention_policy": {
            "decision_rule": (
                "retain the admissible, directly comparable, sample-sufficient confirmation "
                "with the lowest capped-secondary continuity score"
            ),
            "posterior_role": "screening-level uncertainty and stopping summary only",
            "retained_run_id": retained_score_winner.get("run_id") if retained_score_winner else None,
            "retained_candidate_id": retained_score_winner.get("candidate_id") if retained_score_winner else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner-analysis", required=True)
    parser.add_argument("--output-prescreener", required=True)
    parser.add_argument("--output-posterior", required=True)
    parser.add_argument("--run-script", default="scripts/run_tpbm_dap.sh")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--historical-analyses", nargs="*", default=[])
    parser.add_argument("--shortlist-count", type=int, default=2)
    args = parser.parse_args()

    hyper = HyperPrior()
    winner_analysis_path = Path(args.winner_analysis)
    if not winner_analysis_path.is_absolute():
        winner_analysis_path = (PROJECT_ROOT / winner_analysis_path).resolve()
    reference_analysis = load_json(winner_analysis_path)
    seed_candidate = encode_actual_candidate("seed_current_winner", reference_analysis, hyper)

    candidates = build_candidate_grid(hyper)
    shortlist = shortlist_candidates(candidates, args.shortlist_count)

    prescreener_payload = {
        "method_family": "Bias-aware, Distributor-informed, Multi-observable HB-URCAPA-TPBM",
        "hyperprior": {
            "distributor_geometry": hyper.distributor_geometry,
            "benchmark_context": hyper.benchmark_context,
            "prior_median_center_m": hyper.prior_median_center_m,
            "prior_median_sigma_m": hyper.prior_median_sigma_m,
            "prior_gsd_center": hyper.prior_gsd_center,
            "prior_gsd_sigma": hyper.prior_gsd_sigma,
            "breakup_center": hyper.breakup_center,
            "breakup_ln_sigma": hyper.breakup_ln_sigma,
            "coalescence_center": hyper.coalescence_center,
            "coalescence_ln_sigma": hyper.coalescence_ln_sigma,
            "lift_center": hyper.lift_center,
            "lift_sigma": hyper.lift_sigma,
            "td_center": hyper.td_center,
            "td_sigma": hyper.td_sigma,
            "source_core_center": hyper.source_core_center,
            "source_core_sigma": hyper.source_core_sigma,
            "source_edge_center": hyper.source_edge_center,
            "source_edge_sigma": hyper.source_edge_sigma,
            "source_skew_center": hyper.source_skew_center,
            "source_skew_sigma": hyper.source_skew_sigma,
        },
        "seed_reference": {
            "run_id": reference_analysis["run_id"],
            "analysis_path": str(winner_analysis_path.relative_to(PROJECT_ROOT)),
            "candidate": seed_candidate,
        },
        "evaluated_candidates": candidates,
        "shortlist": shortlist,
        "execution": {
            "enabled": bool(args.execute),
            "requested_count": int(args.shortlist_count),
            "run_script": str(Path(args.run_script)),
        },
    }
    Path(args.output_prescreener).write_text(json.dumps(prescreener_payload, indent=2))

    historical_analyses: list[dict[str, Any]] = []
    historical_candidates: list[dict[str, Any]] = []
    actual_runs: list[dict[str, Any]] = [
        {
            "candidate_id": "seed_current_winner",
            "run_id": reference_analysis["run_id"],
            "analysis_path": str(winner_analysis_path.relative_to(PROJECT_ROOT)),
            "method_label": reference_analysis.get("method_label", ""),
            "admissible": bool(reference_analysis["feasibility_gate"]["admissible"]),
            "sufficient": bool(reference_analysis["window_sufficiency"]["sufficient_for_ranked_direct_comparison"]),
            "directly_comparable": bool(reference_analysis["score_basis"]["directly_comparable_to_retained_ladder"]),
            "bulk_relative_error": float(reference_analysis["bulk_holdup"]["relative_error"]),
            "gas_ipe": float(reference_analysis["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"]),
            "velocity_ipe": float(reference_analysis["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"]),
            "stationarity_drift": float(reference_analysis["stationarity"]["relative_drift"]),
            "pressure_usable": bool(reference_analysis["feasibility_gate"]["pressure_usable"]),
            "final_ranking_score": float(reference_analysis["final_ranking_score"]),
        }
    ]

    historical_paths: list[Path] = []
    for raw_path in args.historical_analyses:
        candidate_path = Path(raw_path)
        if not candidate_path.is_absolute():
            candidate_path = (PROJECT_ROOT / candidate_path).resolve()
        if candidate_path.exists():
            historical_paths.append(candidate_path)
    for index, history_path in enumerate(historical_paths, start=1):
        history_analysis = load_json(history_path)
        historical_analyses.append(history_analysis)
        historical_candidates.append(encode_actual_candidate(f"historical_{index}", history_analysis, hyper))
        actual_runs.append(
            {
                "candidate_id": f"historical_{index}",
                "run_id": history_analysis["run_id"],
                "analysis_path": str(history_path.relative_to(PROJECT_ROOT)),
                "method_label": history_analysis.get("method_label", ""),
                "admissible": bool(history_analysis["feasibility_gate"]["admissible"]),
                "sufficient": bool(history_analysis["window_sufficiency"]["sufficient_for_ranked_direct_comparison"]),
                "directly_comparable": bool(history_analysis["score_basis"]["directly_comparable_to_retained_ladder"]),
                "bulk_relative_error": float(history_analysis["bulk_holdup"]["relative_error"]),
                "gas_ipe": float(history_analysis["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"]),
                "velocity_ipe": float(history_analysis["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"]),
                "stationarity_drift": float(history_analysis["stationarity"]["relative_drift"]),
                "pressure_usable": bool(history_analysis["feasibility_gate"]["pressure_usable"]),
                "final_ranking_score": float(history_analysis["final_ranking_score"]),
            }
        )

    if args.execute:
        run_script = Path(args.run_script)
        if not run_script.is_absolute():
            run_script = PROJECT_ROOT / run_script
        print(
            f"[HB-URCAPA] executing {len(shortlist)} shortlisted candidate(s) with "
            "bias-aware, distributor-informed multi-observable screening",
            flush=True,
        )
        for index, candidate in enumerate(shortlist, start=1):
            actual_runs.append(run_candidate(index, candidate, run_script))

    actual_lookup = {item["candidate_id"]: item for item in actual_runs}
    discrepancy_model = build_discrepancy_model([reference_analysis, *historical_analyses])
    candidate_states = [evaluate_candidate_state(seed_candidate, actual_lookup, discrepancy_model)]
    candidate_states.extend(evaluate_candidate_state(candidate, actual_lookup, discrepancy_model) for candidate in candidates)
    candidate_states.extend(
        evaluate_candidate_state(candidate, actual_lookup, discrepancy_model)
        for candidate in historical_candidates
    )
    summary = posterior_summary(candidate_states, reference_analysis)
    actual_state_lookup = {
        str(item["candidate_id"]): item
        for item in candidate_states
        if item.get("evaluation_basis") == "actual_cfd"
    }
    for item in actual_runs:
        state = actual_state_lookup.get(str(item["candidate_id"]))
        if state is not None:
            item["posterior_weight_hint"] = float(state.get("posterior_weight", 0.0))
    posterior_payload = {
        "method_family": "Bias-aware, Distributor-informed, Multi-observable HB-URCAPA-TPBM",
        "approximation_notice": (
            "Posterior weights combine distributor-aware priors with a screening-stage pseudo-likelihood "
            "that is anchored to the capped-secondary continuity score for expensive CFD confirmations. "
            "Retention is decided by the continuity score itself; the posterior is used only for uncertainty "
            "summaries and stopping decisions. This remains a screening-level posterior rather than a fully "
            "converged sampling result."
        ),
        "discrepancy_model": discrepancy_model,
        "actual_runs": actual_runs,
        "posterior": summary,
    }
    Path(args.output_posterior).write_text(json.dumps(posterior_payload, indent=2))


if __name__ == "__main__":
    main()
