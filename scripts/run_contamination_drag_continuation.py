#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SURFACE_TENSION = 0.07
RHO_L = 1000.0
RHO_G = 1.2
GRAVITY = 9.81


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def section_coordinate(section_name: str) -> float:
    token = section_name.split("_")[-1]
    if token.startswith("y"):
        return float(token[1:].replace("p", "."))
    return math.nan


def eotvos_number(diameter_m: float) -> float:
    return max(0.0, GRAVITY * (RHO_L - RHO_G) * diameter_m**2 / SURFACE_TENSION)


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


def local_indicator_summary(reference: dict[str, Any]) -> dict[str, Any]:
    geometry = reference["geometry_m"]
    height = float(geometry["height"])
    width = float(geometry["width"])
    pbm = reference["population_balance"]
    sections: list[dict[str, float]] = []

    gas_wall = wall_profile_summary(reference, "gas_holdup_z0p25")
    vel_wall = wall_profile_summary(reference, "liquid_velocity_z0p25")
    gas_asymmetry = (
        gas_wall["left_edge_mean"] - gas_wall["right_edge_mean"]
    ) / max(abs(gas_wall["core_mean"]), 1.0e-6)
    velocity_wall_ratio = (
        0.5 * (abs(vel_wall["left_edge_mean"]) + abs(vel_wall["right_edge_mean"]))
    ) / max(abs(vel_wall["core_mean"]), 1.0e-6)
    wall_indicator_global = clamp(0.55 * abs(gas_asymmetry) + 0.45 * velocity_wall_ratio, 0.0, 1.0)

    ordered_sections = sorted(
        reference["mass_transfer"]["section_outputs"].items(),
        key=lambda item: section_coordinate(item[0]),
    )
    diameters = [float(item[1]["d32_m"]) for item in ordered_sections]
    slips = [float(item[1]["slip_velocity_m_per_s"]) for item in ordered_sections]
    holdups = [float(item[1]["gas_holdup"]) for item in ordered_sections]

    diameter_clean = clamp(min(diameters) * 0.92, 0.0030, 0.0034)
    diameter_contaminated = clamp(max(diameters) * 1.06, 0.00415, 0.00455)
    slip_clean = clamp(min(slips) - 0.02, 0.16, 0.19)
    slip_contaminated = clamp(max(slips) + 0.03, 0.23, 0.27)
    alpha_contaminated = clamp(max(holdups) * 1.15, 0.010, 0.013)

    weighted_sum = 0.0
    weight_total = 0.0
    for name, values in ordered_sections:
        y_m = section_coordinate(name)
        diameter = float(values["d32_m"])
        slip = float(values["slip_velocity_m_per_s"])
        holdup = float(values["gas_holdup"])
        eotvos = eotvos_number(diameter)
        diameter_indicator = clamp(
            (diameter - diameter_clean) / max(diameter_contaminated - diameter_clean, 1.0e-9),
            0.0,
            1.0,
        )
        slip_indicator = clamp(
            (slip - slip_clean) / max(slip_contaminated - slip_clean, 1.0e-9),
            0.0,
            1.0,
        )
        holdup_indicator = clamp(holdup / max(alpha_contaminated, 1.0e-9), 0.0, 1.0)
        eotvos_indicator = clamp((eotvos - 1.0) / 3.0, 0.0, 1.0)
        distributor_indicator = clamp(1.0 - y_m / max(0.22 * height, 1.0e-9), 0.0, 1.0)
        flow_indicator = 0.5 * (slip_indicator + holdup_indicator)
        morphology_indicator = 0.5 * (diameter_indicator + eotvos_indicator)
        chi = clamp(
            0.25
            * (flow_indicator + morphology_indicator + wall_indicator_global + distributor_indicator),
            0.0,
            1.0,
        )
        weight = max(holdup, 1.0e-6)
        weighted_sum += weight * chi
        weight_total += weight
        sections.append(
            {
                "section_name": name,
                "y_m": y_m,
                "d32_m": diameter,
                "slip_velocity_m_per_s": slip,
                "gas_holdup": holdup,
                "eotvos_number": eotvos,
                "diameter_indicator": diameter_indicator,
                "slip_indicator": slip_indicator,
                "holdup_indicator": holdup_indicator,
                "eotvos_indicator": eotvos_indicator,
                "distributor_indicator": distributor_indicator,
                "wall_indicator": wall_indicator_global,
                "chi": chi,
            }
        )

    weighted_chi = weighted_sum / max(weight_total, 1.0e-12)
    source_core_fraction = clamp(0.36 + 0.05 * weighted_chi, 0.36, 0.43)
    source_edge_ratio = clamp(0.82 - 0.08 * weighted_chi, 0.72, 0.84)
    source_skew = clamp(0.04 * gas_asymmetry, -0.04, 0.04)

    return {
        "sections": sections,
        "weighted_chi": weighted_chi,
        "wall_indicator_global": wall_indicator_global,
        "gas_profile_asymmetry": gas_asymmetry,
        "velocity_wall_ratio": velocity_wall_ratio,
        "diameter_clean_m": diameter_clean,
        "diameter_contaminated_m": diameter_contaminated,
        "slip_clean_m_per_s": slip_clean,
        "slip_contaminated_m_per_s": slip_contaminated,
        "alpha_contaminated": alpha_contaminated,
        "source_core_fraction": source_core_fraction,
        "source_edge_ratio": source_edge_ratio,
        "source_skew": source_skew,
        "representative_width_m": width,
    }


def branch_config(reference: dict[str, Any], variant: str) -> dict[str, Any]:
    summary = local_indicator_summary(reference)
    weighted_chi = float(summary["weighted_chi"])
    pbm = reference["population_balance"]

    td_sigma = clamp(float(reference["turbulent_dispersion_sigmas"][0]) - 0.03 * weighted_chi, 0.78, 0.84)
    prior_median_m = clamp(float(pbm["prior_median_m"]) * (1.0 + 0.015 * weighted_chi), 0.00395, 0.00410)
    prior_gsd = clamp(float(pbm["prior_geometric_standard_deviation"]) + 0.020 * weighted_chi, 1.12, 1.17)
    breakup = clamp(float(pbm["breakup_efficiency_multiplier"]) - 0.020 * weighted_chi, 0.75, 0.79)
    coalescence = clamp(float(pbm["coalescence_efficiency_multiplier"]) + 0.020 * weighted_chi, 1.24, 1.30)
    clean_lower = clamp(0.88 - 0.03 * weighted_chi, 0.84, 0.88)
    contaminated_upper = clamp(1.08 + 0.04 * weighted_chi, 1.08, 1.12)

    mesh_cells = [12, 60, 2]
    run_prefix = "clmcd_tpbm_h1"
    method_suffix = "primary continuation"
    if variant == "h2":
        mesh_cells = [12, 60, 3]
        run_prefix = "clmcd_tpbm_h2"
        method_suffix = "richer-spanwise fallback"

    return {
        "variant": variant,
        "method_family": "Local contamination- and morphology-conditioned drag continuation with circulation safeguard",
        "reference_run_id": reference["run_id"],
        "implementation_mode": (
            "project-local drag model that blends clean and contaminated drag envelopes from "
            "Tomiyama, Ishii-Zuber, and Schiller-Naumann using a bounded local chi field; "
            "Tomiyama lift/wall response and bounded TD/source updates remain workflow-layer conditioned"
        ),
        "literature_basis": [
            "10.1016/j.cherd.2024.04.026",
            "10.1016/j.ijmultiphaseflow.2025.105173",
            "10.1016/j.ijmultiphaseflow.2024.104969",
            "10.3390/chemengineering9060144",
            "10.3390/chemengineering9020029",
            "10.1007/s42757-025-0241-6",
        ],
        "local_indicator_summary": summary,
        "effective_parameters": {
            "drag_model": "contaminationMorphologyBlend",
            "drag_extra_libs": ["liblocalContaminationDrag.so"],
            "drag_A": 24.0,
            "diameter_clean_m": summary["diameter_clean_m"],
            "diameter_contaminated_m": summary["diameter_contaminated_m"],
            "slip_clean_m_per_s": summary["slip_clean_m_per_s"],
            "slip_contaminated_m_per_s": summary["slip_contaminated_m_per_s"],
            "alpha_contaminated": summary["alpha_contaminated"],
            "eotvos_clean": 1.0,
            "eotvos_contaminated": 4.0,
            "wall_band_fraction": 0.18,
            "distributor_decay_fraction": 0.22,
            "clean_lower_fraction_of_ishii": clean_lower,
            "contaminated_upper_fraction_of_ishii": contaminated_upper,
            "lift_model": "Tomiyama",
            "wall_model": "Tomiyama",
            "td_sigma": td_sigma,
            "prior_median_m": prior_median_m,
            "prior_geometric_standard_deviation": prior_gsd,
            "breakup_efficiency_multiplier": breakup,
            "coalescence_efficiency_multiplier": coalescence,
            "source_core_fraction": summary["source_core_fraction"],
            "source_edge_ratio": summary["source_edge_ratio"],
            "source_skew": summary["source_skew"],
        },
        "distributor_inference": {
            "mode": "literature-bounded reduced multi-source map",
            "evidence": (
                "core width and edge attenuation are bounded using the low-Ug flat/rectangular distributor literature, "
                "while skew is inferred from the measured left-right gas-profile asymmetry instead of being fixed to zero"
            ),
        },
        "circulation_safeguard_rule": {
            "description": "Retire a branch if it gains little in gas IPE while materially worsening liquid-velocity IPE.",
            "gas_improvement_materiality": 0.05,
            "velocity_degradation_absolute": 0.30,
            "velocity_degradation_relative": 0.20,
        },
        "structural_continuation": {
            "run_prefix": run_prefix,
            "mesh_cells": mesh_cells,
            "end_time_s": 22.0,
            "time_step_schedule": "1.0:0.0010,6.0:0.0030,22.0:0.0050" if variant == "h1" else "1.0:0.0008,6.0:0.0022,22.0:0.0030",
            "field_write_interval_s": 1.0 if variant == "h1" else 0.5,
            "holdup_write_interval_s": 0.5 if variant == "h1" else 0.25,
            "target_max_co": 0.30 if variant == "h1" else 0.22,
            "primary_window_s": [10.0, 15.0],
            "long_window_s": [14.0, 20.0],
            "method_suffix": method_suffix,
        },
    }


def build_local_drag_model(build_script: Path) -> None:
    subprocess.run(["bash", str(build_script)], cwd=PROJECT_ROOT, check=True, text=True, capture_output=True)


def run_case(config: dict[str, Any], run_script: Path) -> str:
    effective = config["effective_parameters"]
    structural = config["structural_continuation"]
    env = os.environ.copy()
    env.update(
        {
            "RUN_PREFIX": structural["run_prefix"],
            "CASE_KIND": "novel",
            "METHOD_LABEL": (
                "Local contamination- and morphology-conditioned drag continuation "
                f"({structural['method_suffix']}; local drag envelope with circulation safeguard)"
            ),
            "DRAG_MODEL": effective["drag_model"],
            "DRAG_EXTRA_LIBS": ",".join(effective["drag_extra_libs"]),
            "DRAG_A": f"{effective['drag_A']:.3f}",
            "DRAG_DIAMETER_CLEAN_M": f"{effective['diameter_clean_m']:.8f}",
            "DRAG_DIAMETER_CONTAMINATED_M": f"{effective['diameter_contaminated_m']:.8f}",
            "DRAG_SLIP_CLEAN_MPS": f"{effective['slip_clean_m_per_s']:.5f}",
            "DRAG_SLIP_CONTAMINATED_MPS": f"{effective['slip_contaminated_m_per_s']:.5f}",
            "DRAG_ALPHA_CONTAMINATED": f"{effective['alpha_contaminated']:.5f}",
            "DRAG_EOTVOS_CLEAN": f"{effective['eotvos_clean']:.3f}",
            "DRAG_EOTVOS_CONTAMINATED": f"{effective['eotvos_contaminated']:.3f}",
            "DRAG_WALL_BAND_FRACTION": f"{effective['wall_band_fraction']:.3f}",
            "DRAG_DISTRIBUTOR_DECAY_FRACTION": f"{effective['distributor_decay_fraction']:.3f}",
            "DRAG_CLEAN_LOWER_FRACTION": f"{effective['clean_lower_fraction_of_ishii']:.4f}",
            "DRAG_CONTAMINATED_UPPER_FRACTION": f"{effective['contaminated_upper_fraction_of_ishii']:.4f}",
            "LIFT_MODEL": effective["lift_model"],
            "WALL_MODEL": effective["wall_model"],
            "PBM_PRIOR_MEDIAN_M": f"{effective['prior_median_m']:.8f}",
            "PBM_PRIOR_GEO_SIGMA": f"{effective['prior_geometric_standard_deviation']:.4f}",
            "PBM_BREAKUP_EFFICIENCY_MULTIPLIER": f"{effective['breakup_efficiency_multiplier']:.4f}",
            "PBM_COALESCENCE_EFFICIENCY_MULTIPLIER": f"{effective['coalescence_efficiency_multiplier']:.4f}",
            "TD_SIGMA": f"{effective['td_sigma']:.4f}",
            "DISTRIBUTOR_SOURCE_MODE": "reduced_multi_source",
            "SOURCE_CORE_FRACTION": f"{effective['source_core_fraction']:.4f}",
            "SOURCE_EDGE_RATIO": f"{effective['source_edge_ratio']:.4f}",
            "SOURCE_SKEW": f"{effective['source_skew']:.4f}",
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


def scientific_success(reference_direct: dict[str, Any], challenger_direct: dict[str, Any], safeguard_direct: dict[str, Any]) -> dict[str, Any]:
    score_improved = float(challenger_direct["final_ranking_score"]) < float(reference_direct["final_ranking_score"])
    bulk_improved = (
        float(reference_direct["bulk_holdup"]["relative_error"])
        - float(challenger_direct["bulk_holdup"]["relative_error"])
    ) > 0.08
    velocity_not_catastrophic = not bool(safeguard_direct["triggered"])
    material_positive = score_improved or (bulk_improved and velocity_not_catastrophic)
    return {
        "score_improved": score_improved,
        "bulk_bias_materially_lowered": bulk_improved,
        "velocity_not_catastrophic": velocity_not_catastrophic,
        "scientifically_positive": material_positive and bool(challenger_direct["feasibility_gate"]["admissible"]),
    }


def inject_metadata(run_id: str, config: dict[str, Any], comparison: dict[str, Any]) -> None:
    for suffix in ("prediction", "analysis"):
        path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_{suffix}.json"
        payload = load_json(path)
        payload["contamination_drag_continuation"] = config
        payload["circulation_safeguard"] = comparison["same_basis_10_15"]["circulation_safeguard"]
        payload["scientific_verdict"] = comparison["scientific_verdict"]
        write_json(path, payload)
    write_json(PROJECT_ROOT / "results" / "processed" / f"{run_id}_contamination_drag_config.json", config)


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
    parser.add_argument("--run-script", default=str(PROJECT_ROOT / "scripts" / "run_tpbm_dap.sh"))
    parser.add_argument("--build-script", default=str(PROJECT_ROOT / "scripts" / "build_local_drag_model.sh"))
    parser.add_argument("--variant", choices=("h1", "h2"), default="h1")
    args = parser.parse_args()

    reference_analysis_path = Path(args.reference_analysis).resolve()
    reference_prediction_path = Path(args.reference_prediction).resolve()
    run_script = Path(args.run_script).resolve()
    build_script = Path(args.build_script).resolve()

    reference = load_json(reference_analysis_path)
    config = branch_config(reference, args.variant)
    build_local_drag_model(build_script)
    run_id = run_case(config, run_script)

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
    verdict = scientific_success(reference_direct, challenger_direct, safeguard_direct)

    comparison = {
        "reference_run_id": reference["run_id"],
        "challenger_run_id": run_id,
        "variant": args.variant,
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
        "scientific_verdict": verdict,
        "contamination_drag_continuation": config,
    }

    inject_metadata(run_id, config, comparison)
    write_json(PROJECT_ROOT / "results" / "summaries" / f"{run_id}_vs_{reference['run_id']}.json", comparison)
    print(run_id)


if __name__ == "__main__":
    main()
