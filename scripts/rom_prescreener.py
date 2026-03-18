#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


UG = 0.002
BENCHMARK_BULK_HOLDUP = 0.0034470119448778464
RHO_L = 1000.0
RHO_G = 1.2
SIGMA = 0.07
GRAVITY = 9.81
COLUMN_HEIGHT_M = 0.50
FIXED_BINS_M = [0.0027, 0.00325, 0.00385]
BASE_FRACTIONS = [0.12, 0.58, 0.30]


def d32(diameters_m: list[float], fractions: list[float]) -> float:
    numerator = sum(frac * diameter**3 for diameter, frac in zip(diameters_m, fractions))
    denominator = sum(frac * diameter**2 for diameter, frac in zip(diameters_m, fractions))
    return numerator / max(denominator, 1.0e-12)


def aspect_ratio_proxy(diameter_m: float) -> float:
    eotvos = GRAVITY * (RHO_L - RHO_G) * diameter_m**2 / SIGMA
    return 1.0 + 0.163 * max(eotvos, 0.0) ** 0.757


def structural_penalty(spanwise_cells: int) -> float:
    return min(0.20, 0.20 / max(spanwise_cells, 1))


def fractions_from_multipliers(
    breakup_multiplier: float,
    coalescence_multiplier: float,
) -> list[float]:
    small = BASE_FRACTIONS[0] * breakup_multiplier / math.sqrt(coalescence_multiplier)
    middle = BASE_FRACTIONS[1]
    large = BASE_FRACTIONS[2] * coalescence_multiplier / math.sqrt(breakup_multiplier)
    total = small + middle + large
    return [small / total, middle / total, large / total]


def shape_aware_controls(
    diameters_m: list[float],
    base_lift_coeff: float,
    base_td_sigma: float,
    wall_factor: float,
) -> dict[str, list[float]]:
    aspect_ratios = [aspect_ratio_proxy(diameter) for diameter in diameters_m]
    lift_coeffs = [
        base_lift_coeff / max(ratio ** 0.55, 1.0)
        for ratio in aspect_ratios
    ]
    td_sigmas = [
        base_td_sigma * max(1.0, ratio ** 0.35)
        for ratio in aspect_ratios
    ]
    wall_cw1 = [
        -0.01 * wall_factor / max(ratio ** 0.2, 1.0)
        for ratio in aspect_ratios
    ]
    wall_cw2 = [
        0.05 * wall_factor * max(ratio ** 0.2, 1.0)
        for ratio in aspect_ratios
    ]
    return {
        "aspect_ratio_proxy": aspect_ratios,
        "lift_coefficients": lift_coeffs,
        "td_sigmas": td_sigmas,
        "wall_cw1": wall_cw1,
        "wall_cw2": wall_cw2,
    }


def closure_drag_coefficient(
    effective_diameter_m: float,
    wall_factor: float,
    spanwise_cells: int,
    multi_class: bool,
) -> float:
    base_cd = 0.62 if effective_diameter_m >= 0.003 else 0.78
    if multi_class:
        base_cd *= 0.97
    if spanwise_cells > 1:
        base_cd *= 0.98
    if wall_factor > 0.0:
        base_cd *= 0.985
    return base_cd


def predicted_slip_velocity(
    effective_diameter_m: float,
    wall_factor: float,
    spanwise_cells: int,
    multi_class: bool,
) -> float:
    c_d = closure_drag_coefficient(effective_diameter_m, wall_factor, spanwise_cells, multi_class)
    slip = math.sqrt(max(1.0e-12, 4.0 * GRAVITY * effective_diameter_m / (3.0 * c_d)))
    if multi_class:
        slip *= 0.95
    if spanwise_cells > 1:
        slip *= 1.03
    if wall_factor > 0.0:
        slip *= 1.02
    return slip


def local_profile_proxy(
    effective_diameter_m: float,
    fractions: list[float],
    base_lift_coeff: float,
    base_td_sigma: float,
    wall_factor: float,
) -> float:
    variance = sum(frac * (diameter - effective_diameter_m) ** 2 for frac, diameter in zip(fractions, FIXED_BINS_M))
    spread = math.sqrt(max(variance, 0.0)) / max(effective_diameter_m, 1.0e-9)
    diameter_bias = abs(effective_diameter_m - 0.00325) / 0.00045
    lift_bias = abs(base_lift_coeff - 0.10) / 0.03
    sigma_bias = abs(base_td_sigma - 0.90) / 0.25
    wall_bias = abs(wall_factor - 1.0)
    return 0.50 * diameter_bias + 0.25 * spread + 0.15 * lift_bias + 0.05 * sigma_bias + 0.05 * wall_bias


def stability_proxy(fractions: list[float], controls: dict[str, list[float]]) -> float:
    penalty = 0.0
    if fractions and fractions[0] > 0.18:
        penalty += 0.25 * (fractions[0] - 0.18) / 0.05
    if len(fractions) >= 3 and fractions[2] > 0.38:
        penalty += 0.30 * (fractions[2] - 0.38) / 0.05
    if max(controls["td_sigmas"]) > 1.25:
        penalty += 0.20
    if min(controls["lift_coefficients"]) < 0.055:
        penalty += 0.15
    return penalty


def evaluate(candidate: dict[str, object]) -> dict[str, object]:
    diameters_m = candidate["diameters_m"]
    fractions = candidate["fractions"]
    multi_class = candidate["phase_mode"] != "monodisperse"
    effective_diameter_m = d32(diameters_m, fractions)
    controls = shape_aware_controls(
        diameters_m=diameters_m,
        base_lift_coeff=candidate["base_lift_coeff"],
        base_td_sigma=candidate["base_td_sigma"],
        wall_factor=candidate["wall_factor"],
    )
    slip_velocity = predicted_slip_velocity(
        effective_diameter_m=effective_diameter_m,
        wall_factor=candidate["wall_factor"],
        spanwise_cells=candidate["spanwise_cells"],
        multi_class=multi_class,
    )
    predicted_holdup = UG / max(slip_velocity, 1.0e-9)
    eotvos = GRAVITY * (RHO_L - RHO_G) * effective_diameter_m**2 / SIGMA
    weber = RHO_L * slip_velocity**2 * effective_diameter_m / SIGMA
    hydrodynamic_timescale_s = COLUMN_HEIGHT_M / max(slip_velocity, 1.0e-6)
    holdup_misfit = abs(predicted_holdup - BENCHMARK_BULK_HOLDUP) / BENCHMARK_BULK_HOLDUP
    profile_proxy = local_profile_proxy(
        effective_diameter_m=effective_diameter_m,
        fractions=fractions,
        base_lift_coeff=candidate["base_lift_coeff"],
        base_td_sigma=candidate["base_td_sigma"],
        wall_factor=candidate["wall_factor"],
    )
    stability = stability_proxy(fractions, controls)
    score = (
        0.45 * holdup_misfit
        + 0.25 * profile_proxy
        + 0.15 * structural_penalty(candidate["spanwise_cells"])
        + 0.15 * stability
    )
    return {
        **candidate,
        "effective_diameter_m": effective_diameter_m,
        "predicted_slip_velocity_m_per_s": slip_velocity,
        "predicted_bulk_holdup": predicted_holdup,
        "holdup_misfit": holdup_misfit,
        "eotvos_number": eotvos,
        "weber_number": weber,
        "hydrodynamic_timescale_s": hydrodynamic_timescale_s,
        "profile_proxy": profile_proxy,
        "stability_proxy": stability,
        "aspect_ratio_proxy": controls["aspect_ratio_proxy"],
        "classwise_lift_coefficients": controls["lift_coefficients"],
        "classwise_td_sigmas": controls["td_sigmas"],
        "classwise_wall_cw1": controls["wall_cw1"],
        "classwise_wall_cw2": controls["wall_cw2"],
        "prescreener_score": score,
    }


def candidate_family() -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = [
        {
            "candidate_id": "retained_mono_reference",
            "phase_mode": "monodisperse",
            "diameters_m": [0.00325],
            "fractions": [1.0],
            "base_lift_coeff": 0.10,
            "base_td_sigma": 1.00,
            "wall_factor": 0.0,
            "spanwise_cells": 1,
        },
        {
            "candidate_id": "thin3d_mono_reference",
            "phase_mode": "monodisperse",
            "diameters_m": [0.00325],
            "fractions": [1.0],
            "base_lift_coeff": 0.10,
            "base_td_sigma": 1.00,
            "wall_factor": 0.0,
            "spanwise_cells": 2,
        },
    ]

    for breakup_multiplier in (0.90, 1.00, 1.10):
        for coalescence_multiplier in (0.95, 1.05, 1.15):
            fractions = fractions_from_multipliers(breakup_multiplier, coalescence_multiplier)
            for base_lift_coeff in (0.08, 0.10):
                for base_td_sigma in (0.80, 0.95, 1.05):
                    for wall_factor in (0.0, 1.0):
                        candidate_id = (
                            f"fb_rdmc_b{breakup_multiplier:.2f}_c{coalescence_multiplier:.2f}_"
                            f"cl{base_lift_coeff:.2f}_td{base_td_sigma:.2f}_w{wall_factor:.1f}"
                        )
                        candidates.append(
                            {
                                "candidate_id": candidate_id,
                                "phase_mode": "fixed_poly3",
                                "diameters_m": FIXED_BINS_M,
                                "fractions": fractions,
                                "breakup_multiplier": breakup_multiplier,
                                "coalescence_multiplier": coalescence_multiplier,
                                "base_lift_coeff": base_lift_coeff,
                                "base_td_sigma": base_td_sigma,
                                "wall_factor": wall_factor,
                                "spanwise_cells": 2,
                            }
                        )
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    evaluated = sorted((evaluate(candidate) for candidate in candidate_family()), key=lambda item: item["prescreener_score"])
    shortlist = [item["candidate_id"] for item in evaluated if item["phase_mode"] == "fixed_poly3"][:4]
    output = {
        "model": "urcapa_fb_rdmc_low_dimensional_prescreener",
        "search_strategy": "fixed_bins_with_breakup_coalescence_multipliers_and_staged_mobility_calibration",
        "physics_basis": [
            "Overall gas holdup is screened with the low-holdup balance epsilon_g ~ U_g / U_slip.",
            "Fixed bins are held benchmark-aligned while inlet fractions adapt through breakup and coalescence multipliers.",
            "Shape-aware corrections modulate class-wise lift, turbulent dispersion, and wall lubrication from Eotvos-based aspect-ratio proxies.",
            "The explicit mobility/deformation correction is reserved for the expensive CFD calibration stage after the low-order shortlist is formed.",
            "Thin-3D structural credibility is penalized explicitly less than the quasi-2D baseline.",
        ],
        "benchmark_bulk_holdup": BENCHMARK_BULK_HOLDUP,
        "fixed_bins_m": FIXED_BINS_M,
        "evaluated_candidates": evaluated,
        "shortlist": shortlist,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
