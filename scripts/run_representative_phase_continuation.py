#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def latest_run_id_for_prefix(prefix: str) -> str:
    case_root = PROJECT_ROOT / "cases" / "novel" / "method_01"
    matches = sorted(case_root.glob(f"{prefix}_*"), key=lambda path: path.stat().st_mtime)
    if not matches:
        raise RuntimeError(f"No case directory found for prefix {prefix}.")
    return matches[-1].name


def last_float_match(text: str, pattern: str) -> float | None:
    matches = re.findall(pattern, text)
    if not matches:
        return None
    return float(matches[-1])


def log_state_summary(foam_log_path: Path) -> dict[str, float | None]:
    if not foam_log_path.exists():
        return {
            "last_time_s": None,
            "last_delta_t_s": None,
            "last_courant_mean": None,
            "last_courant_max": None,
            "last_execution_time_s": None,
            "last_clock_time_s": None,
        }

    text = foam_log_path.read_text(errors="ignore")
    courant_matches = re.findall(
        r"Courant Number mean:\s*([0-9.eE+-]+)\s+max:\s*([0-9.eE+-]+)",
        text,
    )
    last_courant = courant_matches[-1] if courant_matches else (None, None)
    return {
        "last_time_s": last_float_match(text, r"Time =\s*([0-9.eE+-]+)s"),
        "last_delta_t_s": last_float_match(text, r"deltaT =\s*([0-9.eE+-]+)"),
        "last_courant_mean": float(last_courant[0]) if last_courant[0] is not None else None,
        "last_courant_max": float(last_courant[1]) if last_courant[1] is not None else None,
        "last_execution_time_s": last_float_match(text, r"ExecutionTime =\s*([0-9.eE+-]+)\s*s"),
        "last_clock_time_s": last_float_match(text, r"ClockTime =\s*([0-9.eE+-]+)\s*s"),
    }


def record_operational_stop(run_id: str, variant: str, reason: str) -> Path:
    case_dir = PROJECT_ROOT / "cases" / "novel" / "method_01" / run_id
    metadata_path = case_dir / "case_metadata.json"
    foam_log_path = PROJECT_ROOT / "logs" / run_id / "foamRun.log"
    metadata = load_json(metadata_path) if metadata_path.exists() else {}
    state = log_state_summary(foam_log_path)
    payload = {
        "run_id": run_id,
        "variant": variant,
        "status": "operational_negative_result",
        "scientific_rankability": "not rankable",
        "stop_reason": reason,
        "last_time_s": state["last_time_s"],
        "last_delta_t_s": state["last_delta_t_s"],
        "last_courant_mean": state["last_courant_mean"],
        "last_courant_max": state["last_courant_max"],
        "last_execution_time_s": state["last_execution_time_s"],
        "last_clock_time_s": state["last_clock_time_s"],
        "case_metadata_path": str(metadata_path.relative_to(PROJECT_ROOT)) if metadata_path.exists() else "",
        "foam_log_path": str(foam_log_path.relative_to(PROJECT_ROOT)) if foam_log_path.exists() else "",
        "case_metadata": metadata,
    }
    output_path = PROJECT_ROOT / "results" / "novel_methods" / f"{run_id}_stop_summary.json"
    write_json(output_path, payload)
    return output_path


def section_coordinate(section_name: str) -> float:
    token = section_name.split("_")[-1]
    if token.startswith("y"):
        return float(token[1:].replace("p", "."))
    return math.nan


def wall_profile_summary(reference: dict[str, Any], profile_key: str) -> dict[str, float]:
    profile = reference["profiles"][profile_key]
    x = [float(value) for value in profile["x_m"]]
    mean = [float(value) for value in profile["mean"]]
    width = float(reference["geometry_m"]["width"])
    edge_band = 0.18 * width
    core_min = 0.35 * width
    core_max = 0.65 * width
    left_edge = [value for position, value in zip(x, mean) if position <= edge_band]
    right_edge = [value for position, value in zip(x, mean) if position >= width - edge_band]
    core = [value for position, value in zip(x, mean) if core_min <= position <= core_max]
    return {
        "left_edge_mean": sum(left_edge) / max(len(left_edge), 1),
        "right_edge_mean": sum(right_edge) / max(len(right_edge), 1),
        "core_mean": sum(core) / max(len(core), 1),
    }


def indicator_summary(reference: dict[str, Any]) -> dict[str, Any]:
    geometry = reference["geometry_m"]
    height = float(geometry["height"])
    ordered_sections = sorted(
        reference["mass_transfer"]["section_outputs"].items(),
        key=lambda item: section_coordinate(item[0]),
    )

    gas_wall = wall_profile_summary(reference, "gas_holdup_z0p25")
    vel_wall = wall_profile_summary(reference, "liquid_velocity_z0p25")
    gas_asymmetry = (
        gas_wall["left_edge_mean"] - gas_wall["right_edge_mean"]
    ) / max(abs(gas_wall["core_mean"]), 1.0e-6)
    edge_gas_excess = (
        0.5 * (gas_wall["left_edge_mean"] + gas_wall["right_edge_mean"]) - gas_wall["core_mean"]
    ) / max(abs(gas_wall["core_mean"]), 1.0e-6)
    velocity_wall_ratio = (
        0.5 * (abs(vel_wall["left_edge_mean"]) + abs(vel_wall["right_edge_mean"]))
    ) / max(abs(vel_wall["core_mean"]), 1.0e-6)
    wall_indicator = clamp(
        0.40 * abs(gas_asymmetry) + 0.30 * clamp(edge_gas_excess, 0.0, 1.0) + 0.30 * velocity_wall_ratio / 2.5,
        0.0,
        1.0,
    )

    weighted_morph = 0.0
    weighted_top = 0.0
    weighted_distributor = 0.0
    weight_total = 0.0
    sections: list[dict[str, float]] = []

    for name, values in ordered_sections:
        y_m = section_coordinate(name)
        d32 = float(values["d32_m"])
        slip = float(values["slip_velocity_m_per_s"])
        holdup = float(values["gas_holdup"])
        weight = max(float(values["interfacial_area_m2_per_m3"]) * max(holdup, 1.0e-6), 1.0e-6)
        d32_indicator = clamp((d32 - 0.0037) / 0.0014, 0.0, 1.0)
        slip_indicator = clamp((slip - 0.16) / 0.12, 0.0, 1.0)
        holdup_indicator = clamp(holdup / 0.012, 0.0, 1.0)
        top_indicator = clamp((y_m - 0.64 * height) / max(0.36 * height, 1.0e-9), 0.0, 1.0)
        distributor_indicator = clamp(1.0 - y_m / max(0.22 * height, 1.0e-9), 0.0, 1.0)
        morph_indicator = clamp(
            0.28 * d32_indicator
            + 0.24 * slip_indicator
            + 0.18 * holdup_indicator
            + 0.16 * wall_indicator
            + 0.08 * top_indicator
            + 0.06 * distributor_indicator,
            0.0,
            1.0,
        )
        weighted_morph += weight * morph_indicator
        weighted_top += weight * top_indicator
        weighted_distributor += weight * distributor_indicator
        weight_total += weight
        sections.append(
            {
                "section_name": name,
                "y_m": y_m,
                "d32_m": d32,
                "slip_velocity_m_per_s": slip,
                "gas_holdup": holdup,
                "morph_indicator": morph_indicator,
                "top_indicator": top_indicator,
                "distributor_indicator": distributor_indicator,
            }
        )

    mean_d32 = sum(float(values["d32_m"]) for _, values in ordered_sections) / max(len(ordered_sections), 1)
    mean_slip = sum(float(values["slip_velocity_m_per_s"]) for _, values in ordered_sections) / max(len(ordered_sections), 1)
    mean_holdup = sum(float(values["gas_holdup"]) for _, values in ordered_sections) / max(len(ordered_sections), 1)

    return {
        "sections": sections,
        "mean_d32_m": mean_d32,
        "mean_slip_m_per_s": mean_slip,
        "mean_holdup": mean_holdup,
        "wall_indicator": wall_indicator,
        "gas_profile_asymmetry": gas_asymmetry,
        "edge_gas_excess": edge_gas_excess,
        "velocity_wall_ratio": velocity_wall_ratio,
        "morph_indicator_weighted": weighted_morph / max(weight_total, 1.0e-12),
        "top_indicator_weighted": weighted_top / max(weight_total, 1.0e-12),
        "distributor_indicator_weighted": weighted_distributor / max(weight_total, 1.0e-12),
    }


def representative_d32(d_small: float, d_large: float, small_fraction: float) -> float:
    large_fraction = 1.0 - small_fraction
    numerator = small_fraction * d_small**3 + large_fraction * d_large**3
    denominator = small_fraction * d_small**2 + large_fraction * d_large**2
    return numerator / max(denominator, 1.0e-12)


def phase_fraction_for_target(d_small: float, d_large: float, target_d32: float, guess: float) -> float:
    best_fraction = clamp(guess, 0.55, 0.88)
    best_error = abs(representative_d32(d_small, d_large, best_fraction) - target_d32)
    for index in range(551, 881):
        fraction = index / 1000.0
        error = abs(representative_d32(d_small, d_large, fraction) - target_d32)
        if error < best_error:
            best_fraction = fraction
            best_error = error
    return best_fraction


def prescreener_candidates(reference: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    base_bulk = float(reference["bulk_holdup"]["relative_error"])
    base_gas = float(reference["primary_direct_metrics"]["gas_profile_integrated_error"])
    base_velocity = float(reference["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    target_d32 = float(summary["mean_d32_m"])
    morph = float(summary["morph_indicator_weighted"])
    top = float(summary["top_indicator_weighted"])
    distributor = float(summary["distributor_indicator_weighted"])
    wall = float(summary["wall_indicator"])

    specs = [
        {
            "candidate_id": "rpmc_primary",
            "run_prefix": "rpmc2rp_l1",
            "spanwise_cells": 2,
            "end_time_s": 20.0,
            "time_step_schedule": "1.0:0.0010,6.0:0.0025,20.0:0.0040",
            "target_max_co": 0.28,
            "large_share_shift": 0.00,
            "structure_bonus": 0.00,
        },
        {
            "candidate_id": "rpmc_fallback",
            "run_prefix": "rpmc2rp_l2",
            "spanwise_cells": 3,
            "end_time_s": 22.0,
            "time_step_schedule": "1.0:0.0008,6.0:0.0020,22.0:0.0030",
            "target_max_co": 0.22,
            "large_share_shift": -0.03,
            "structure_bonus": 0.08,
        },
    ]

    evaluated: list[dict[str, Any]] = []
    for spec in specs:
        d_small = clamp(target_d32 * (0.79 - 0.03 * wall + 0.01 * spec["structure_bonus"]), 0.0030, 0.00345)
        d_large = clamp(target_d32 * (1.20 + 0.06 * morph + 0.03 * top - 0.01 * spec["structure_bonus"]), 0.00465, 0.00535)
        small_guess = clamp(0.76 - 0.12 * morph - 0.06 * top + spec["large_share_shift"], 0.58, 0.84)
        small_fraction = phase_fraction_for_target(d_small, d_large, target_d32, small_guess)
        large_fraction = 1.0 - small_fraction
        small_lift = clamp(0.06 + 0.02 * (1.0 - wall), 0.06, 0.08)
        large_lift = clamp(0.03 + 0.02 * distributor, 0.03, 0.06)
        small_td = clamp(0.78 + 0.04 * (1.0 - distributor), 0.78, 0.84)
        large_td = clamp(0.98 + 0.10 * morph + 0.04 * top - 0.03 * spec["structure_bonus"], 0.98, 1.10)
        wall_cw1_small = -0.006
        wall_cw1_large = clamp(-0.012 - 0.004 * wall, -0.018, -0.012)
        wall_cw2_small = 0.05
        wall_cw2_large = clamp(0.08 + 0.02 * wall + 0.01 * top, 0.08, 0.11)
        mobility_correction = clamp(0.10 + 0.12 * morph + 0.04 * spec["structure_bonus"], 0.10, 0.22)
        source_core_fraction = clamp(0.34 + 0.05 * distributor + 0.02 * spec["structure_bonus"], 0.34, 0.41)
        source_edge_ratio = clamp(0.80 - 0.06 * wall + 0.03 * top - 0.02 * spec["structure_bonus"], 0.72, 0.86)
        source_skew = clamp(0.04 * summary["gas_profile_asymmetry"], -0.03, 0.03)

        predicted_bulk = base_bulk - 0.45 * large_fraction + 0.05 * wall - 0.04 * spec["structure_bonus"]
        predicted_gas = base_gas - 0.03 * top - 0.04 * wall - 0.03 * spec["structure_bonus"]
        predicted_velocity = base_velocity + 0.18 * large_fraction - 0.12 * spec["structure_bonus"] + 0.04 * distributor
        predicted_score = 0.22 * predicted_bulk + 0.95 * predicted_gas + 1.05 * predicted_velocity

        evaluated.append(
            {
                **spec,
                "d_small_m": d_small,
                "d_large_m": d_large,
                "small_fraction": small_fraction,
                "large_fraction": large_fraction,
                "small_lift": small_lift,
                "large_lift": large_lift,
                "small_td_sigma": small_td,
                "large_td_sigma": large_td,
                "wall_cw1_small": wall_cw1_small,
                "wall_cw1_large": wall_cw1_large,
                "wall_cw2_small": wall_cw2_small,
                "wall_cw2_large": wall_cw2_large,
                "mobility_correction": mobility_correction,
                "source_core_fraction": source_core_fraction,
                "source_edge_ratio": source_edge_ratio,
                "source_skew": source_skew,
                "predicted_bulk_relative_error": predicted_bulk,
                "predicted_gas_ipe": predicted_gas,
                "predicted_velocity_ipe": predicted_velocity,
                "predicted_score": predicted_score,
                "representative_d32_m": representative_d32(d_small, d_large, small_fraction),
            }
        )

    evaluated.sort(key=lambda item: (float(item["predicted_score"]), float(item["predicted_velocity_ipe"])))
    return {
        "method_family": "HB-URCAPA-RPMC-2RP",
        "reference_run_id": reference["run_id"],
        "summary": summary,
        "model_notice": (
            "The prescreener is a transparent surrogate that maps the retained B1 morphology summary into a two-"
            "representative-phase same-stack surrogate. It is used only to select one primary branch and one fallback."
        ),
        "evaluated_candidates": evaluated,
        "shortlist": [item["candidate_id"] for item in evaluated[:2]],
    }


def branch_config(reference: dict[str, Any], prescreener: dict[str, Any], variant: str) -> dict[str, Any]:
    wanted = "rpmc_primary" if variant == "primary" else "rpmc_fallback"
    candidate = next(
        (item for item in prescreener["evaluated_candidates"] if item["candidate_id"] == wanted),
        prescreener["evaluated_candidates"][0],
    )
    return {
        "variant": variant,
        "selected_candidate": candidate,
        "method_family": "HB-URCAPA-RPMC-2RP",
        "project_name": "Representative-Phase Morphology-Conditioned Bubble Surrogate",
        "reference_run_id": reference["run_id"],
        "exact_vs_approximate": {
            "exact": [
                "two gas phases with identical material properties are transported with separate velocity fields",
                "the small and large representative phases carry distinct lift, turbulent-dispersion, and wall-interaction settings",
                "the same repaired G_adm / S_suff / D_cmp gate is used for retention"
            ],
            "approximate": [
                "the current stack does not expose direct PBM-to-representative-phase transport on this branch",
                "the group fractions are fixed at the inlet rather than transported through inter-group source terms",
                "the morphology indicator is inferred from the retained B1 sectionwise summary rather than solved as a field"
            ],
        },
        "literature_basis": [
            "10.1360/nso/20240045",
            "10.1016/j.ces.2024.119909",
            "10.1016/j.ces.2025.122847",
            "10.1016/j.cherd.2024.04.026",
            "10.1016/j.cherd.2025.07.015",
        ],
        "circulation_safeguard_rule": {
            "description": "Retire a branch if liquid-velocity fidelity degrades materially without a commensurate direct gain.",
            "gas_improvement_materiality": 0.03,
            "velocity_degradation_absolute": 0.25,
            "velocity_degradation_relative": 0.16,
        },
        "structural_continuation": {
            "run_prefix": candidate["run_prefix"],
            "mesh_cells": [12, 60, int(candidate["spanwise_cells"])],
            "end_time_s": float(candidate["end_time_s"]),
            "time_step_schedule": str(candidate["time_step_schedule"]),
            "field_write_interval_s": 0.50,
            "holdup_write_interval_s": 0.25,
            "target_max_co": float(candidate["target_max_co"]),
            "primary_window_s": [10.0, 15.0],
            "long_window_s": [14.0, 20.0],
            "method_suffix": "primary representative-phase surrogate" if variant == "primary" else "single structural fallback",
        },
    }


def run_case(config: dict[str, Any], run_script: Path) -> str:
    candidate = config["selected_candidate"]
    structural = config["structural_continuation"]
    env = os.environ.copy()
    env.update(
        {
            "RUN_PREFIX": structural["run_prefix"],
            "CASE_KIND": "novel",
            "PHASE_MODE": "fixed_poly2",
            "METHOD_LABEL": (
                "HB-URCAPA-RPMC-2RP "
                f"({structural['method_suffix']}; representative small and large gas phases)"
            ),
            "DRAG_MODEL": "IshiiZuber",
            "LIFT_MODEL": "constantCoefficient",
            "LIFT_COEFF": "0.06",
            "CLASS_LIFT_COEFFS": f"{candidate['small_lift']:.4f},{candidate['large_lift']:.4f}",
            "TD_MODEL": "Burns",
            "TD_SIGMA": f"{candidate['small_td_sigma']:.4f}",
            "CLASS_TD_SIGMAS": f"{candidate['small_td_sigma']:.4f},{candidate['large_td_sigma']:.4f}",
            "WALL_MODEL": "Antal",
            "WALL_CW1": f"{candidate['wall_cw1_small']:.4f}",
            "WALL_CW2": f"{candidate['wall_cw2_small']:.4f}",
            "CLASS_WALL_CW1S": f"{candidate['wall_cw1_small']:.4f},{candidate['wall_cw1_large']:.4f}",
            "CLASS_WALL_CW2S": f"{candidate['wall_cw2_small']:.4f},{candidate['wall_cw2_large']:.4f}",
            "MOBILITY_CORRECTION": f"{candidate['mobility_correction']:.4f}",
            "GAS_CLASS_DIAMETERS_M": f"{candidate['d_small_m']:.8f},{candidate['d_large_m']:.8f}",
            "GAS_CLASS_FRACTIONS": f"{candidate['small_fraction']:.4f},{candidate['large_fraction']:.4f}",
            "DISTRIBUTOR_SOURCE_MODE": "reduced_multi_source",
            "SOURCE_CORE_FRACTION": f"{candidate['source_core_fraction']:.4f}",
            "SOURCE_EDGE_RATIO": f"{candidate['source_edge_ratio']:.4f}",
            "SOURCE_SKEW": f"{candidate['source_skew']:.4f}",
            "CELLS_X": str(structural["mesh_cells"][0]),
            "CELLS_Y": str(structural["mesh_cells"][1]),
            "CELLS_Z": str(structural["mesh_cells"][2]),
            "END_TIME_S": f"{structural['end_time_s']:.1f}",
            "FIELD_WRITE_INTERVAL_S": f"{structural['field_write_interval_s']:.2f}",
            "HOLDUP_WRITE_INTERVAL_S": f"{structural['holdup_write_interval_s']:.2f}",
            "AVG_START_S": f"{structural['primary_window_s'][0]:.1f}",
            "AVG_END_S": f"{structural['primary_window_s'][1]:.1f}",
            "TARGET_MAX_CO": f"{structural['target_max_co']:.2f}",
            "TIME_STEP_SCHEDULE": str(structural["time_step_schedule"]),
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
    return completed.stdout.strip().splitlines()[-1]


def reanalyze(prediction_path: Path, output_path: Path, metrics_path: Path, avg_start: float, avg_end: float, tag: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "compute_validation_metrics.py"),
            "--prediction",
            str(prediction_path),
            "--reference-dir",
            str(PROJECT_ROOT / "literature" / "extracted_data"),
            "--output",
            str(output_path),
            "--metrics",
            str(metrics_path),
            "--avg-start",
            f"{avg_start:.2f}",
            "--avg-end",
            f"{avg_end:.2f}",
            "--analysis-tag",
            tag,
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def circulation_safeguard(reference_case: dict[str, Any], challenger_case: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    rule = config["circulation_safeguard_rule"]
    reference_gas = float(reference_case["primary_direct_metrics"]["gas_profile_integrated_error"])
    challenger_gas = float(challenger_case["primary_direct_metrics"]["gas_profile_integrated_error"])
    reference_velocity = float(reference_case["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    challenger_velocity = float(challenger_case["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    gas_improvement = reference_gas - challenger_gas
    velocity_degradation = challenger_velocity - reference_velocity
    triggered = (
        gas_improvement < float(rule["gas_improvement_materiality"])
        and velocity_degradation > max(
            float(rule["velocity_degradation_absolute"]),
            float(rule["velocity_degradation_relative"]) * max(reference_velocity, 1.0e-9),
        )
    )
    return {
        "reference_run_id": reference_case["run_id"],
        "challenger_run_id": challenger_case["run_id"],
        "reference_gas_ipe": reference_gas,
        "challenger_gas_ipe": challenger_gas,
        "reference_velocity_ipe": reference_velocity,
        "challenger_velocity_ipe": challenger_velocity,
        "gas_improvement": gas_improvement,
        "velocity_degradation": velocity_degradation,
        "triggered": triggered,
    }


def positive_result_summary(
    reference_direct: dict[str, Any],
    challenger_direct: dict[str, Any],
    safeguard_direct: dict[str, Any],
    reference_long: dict[str, Any],
    challenger_long: dict[str, Any],
) -> dict[str, Any]:
    ref_bulk = float(reference_direct["bulk_holdup"]["relative_error"])
    new_bulk = float(challenger_direct["bulk_holdup"]["relative_error"])
    ref_bulk_long = float(reference_long["bulk_holdup"]["relative_error"])
    new_bulk_long = float(challenger_long["bulk_holdup"]["relative_error"])
    ref_gas = float(reference_direct["primary_direct_metrics"]["gas_profile_integrated_error"])
    new_gas = float(challenger_direct["primary_direct_metrics"]["gas_profile_integrated_error"])
    ref_velocity = float(reference_direct["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    new_velocity = float(challenger_direct["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    ref_score = float(reference_direct["final_ranking_score"])
    new_score = float(challenger_direct["final_ranking_score"])
    criterion_1 = bool(challenger_direct["feasibility_gate"]["admissible"]) and new_score < ref_score
    criterion_2 = new_gas < ref_gas and new_velocity < ref_velocity and new_bulk <= ref_bulk + 0.10
    criterion_3 = (ref_bulk - new_bulk) > 0.20 and not safeguard_direct["triggered"]
    criterion_4 = (
        (ref_bulk - new_bulk) > 0.20
        and (ref_bulk_long - new_bulk_long) > 0.20
        and new_velocity <= ref_velocity + 0.35
    )
    return {
        "criterion_1_score_win": criterion_1,
        "criterion_2_both_direct_improved": criterion_2,
        "criterion_3_bulk_relief_with_velocity_guard": criterion_3,
        "criterion_4_subresult_only": criterion_4,
        "common_window_bulk_relief": ref_bulk - new_bulk,
        "long_window_bulk_relief": ref_bulk_long - new_bulk_long,
        "scientifically_positive": criterion_1 or criterion_2 or criterion_3 or criterion_4,
    }


def inject_metadata(run_id: str, config: dict[str, Any], comparison: dict[str, Any], prescreener: dict[str, Any]) -> None:
    for suffix in ("prediction", "analysis"):
        path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_{suffix}.json"
        payload = load_json(path)
        payload["representative_phase_rpmc"] = config
        payload["representative_phase_prescreener"] = {
            "shortlist": prescreener["shortlist"],
            "selected_candidate": config["selected_candidate"]["candidate_id"],
        }
        payload["circulation_safeguard"] = comparison["same_basis_10_15"]["circulation_safeguard"]
        payload["positive_result_summary"] = comparison["positive_result_summary"]
        write_json(path, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference-analysis",
        default=str(PROJECT_ROOT / "results" / "processed" / "hburcapa_tpbm_b1_20260312_123737_analysis.json"),
    )
    parser.add_argument(
        "--reference-prediction",
        default=str(PROJECT_ROOT / "results" / "processed" / "hburcapa_tpbm_b1_20260312_123737_prediction.json"),
    )
    parser.add_argument("--run-script", default=str(PROJECT_ROOT / "scripts" / "run_lowfi.sh"))
    parser.add_argument("--variant", choices=("primary", "fallback"), default="primary")
    parser.add_argument(
        "--prescreener-output",
        default=str(PROJECT_ROOT / "results" / "processed" / "rpmc2rp_prescreener.json"),
    )
    args = parser.parse_args()

    reference_analysis_path = Path(args.reference_analysis).resolve()
    reference_prediction_path = Path(args.reference_prediction).resolve()
    run_script = Path(args.run_script).resolve()
    prescreener_output = Path(args.prescreener_output).resolve()

    reference = load_json(reference_analysis_path)
    summary = indicator_summary(reference)
    prescreener = prescreener_candidates(reference, summary)
    write_json(prescreener_output, prescreener)

    config = branch_config(reference, prescreener, args.variant)
    try:
        run_id = run_case(config, run_script)
    except subprocess.CalledProcessError as exc:
        run_id = latest_run_id_for_prefix(config["structural_continuation"]["run_prefix"])
        record_operational_stop(
            run_id,
            args.variant,
            f"run_lowfi.sh failed with exit code {exc.returncode}; see foamRun log for the last completed state",
        )
        raise

    new_prediction_path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_prediction.json"
    new_analysis_path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_analysis.json"

    reference_direct_path = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg10_15_analysis.json"
    reference_direct_metrics = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg10_15_metrics.json"
    reanalyze(reference_prediction_path, reference_direct_path, reference_direct_metrics, 10.0, 15.0, "avg10_15")

    reference_long_path = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg14_20_analysis.json"
    reference_long_metrics = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg14_20_metrics.json"
    reanalyze(reference_prediction_path, reference_long_path, reference_long_metrics, 14.0, 20.0, "avg14_20")

    new_long_path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_avg14_20_analysis.json"
    new_long_metrics = PROJECT_ROOT / "results" / "novel_methods" / f"{run_id}_avg14_20_metrics.json"
    reanalyze(new_prediction_path, new_long_path, new_long_metrics, 14.0, 20.0, "avg14_20")

    reference_direct = load_json(reference_direct_path)
    challenger_direct = load_json(new_analysis_path)
    reference_long = load_json(reference_long_path)
    challenger_long = load_json(new_long_path)

    safeguard_direct = circulation_safeguard(reference_direct, challenger_direct, config)
    safeguard_long = circulation_safeguard(reference_long, challenger_long, config)
    positive = positive_result_summary(reference_direct, challenger_direct, safeguard_direct, reference_long, challenger_long)

    comparison = {
        "reference_run_id": reference["run_id"],
        "challenger_run_id": run_id,
        "variant": args.variant,
        "selected_candidate": config["selected_candidate"],
        "same_basis_10_15": {
            "reference_score": float(reference_direct["final_ranking_score"]),
            "challenger_score": float(challenger_direct["final_ranking_score"]),
            "reference_bulk_relative_error": float(reference_direct["bulk_holdup"]["relative_error"]),
            "challenger_bulk_relative_error": float(challenger_direct["bulk_holdup"]["relative_error"]),
            "reference_gas_ipe": float(reference_direct["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "challenger_gas_ipe": float(challenger_direct["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "reference_velocity_ipe": float(reference_direct["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            "challenger_velocity_ipe": float(challenger_direct["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            "circulation_safeguard": safeguard_direct,
        },
        "long_window_14_20": {
            "reference_score": float(reference_long["final_ranking_score"]),
            "challenger_score": float(challenger_long["final_ranking_score"]),
            "reference_bulk_relative_error": float(reference_long["bulk_holdup"]["relative_error"]),
            "challenger_bulk_relative_error": float(challenger_long["bulk_holdup"]["relative_error"]),
            "reference_gas_ipe": float(reference_long["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "challenger_gas_ipe": float(challenger_long["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "reference_velocity_ipe": float(reference_long["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            "challenger_velocity_ipe": float(challenger_long["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            "circulation_safeguard": safeguard_long,
        },
        "positive_result_summary": positive,
        "representative_phase_rpmc": config,
    }

    inject_metadata(run_id, config, comparison, prescreener)
    write_json(PROJECT_ROOT / "results" / "processed" / f"{run_id}_rpmc2rp_config.json", config)
    write_json(PROJECT_ROOT / "results" / "summaries" / f"{run_id}_vs_{reference['run_id']}.json", comparison)
    print(run_id)


if __name__ == "__main__":
    main()
