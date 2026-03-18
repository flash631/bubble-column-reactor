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
WATER_KINEMATIC_VISCOSITY = 1.0e-6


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


def reynolds_number(diameter_m: float, slip_m_per_s: float) -> float:
    return abs(slip_m_per_s) * diameter_m / WATER_KINEMATIC_VISCOSITY


def profile_wall_summary(reference: dict[str, Any], profile_key: str) -> dict[str, float]:
    profile = reference["profiles"][profile_key]
    x = [float(value) for value in profile["x_m"]]
    mean = [float(value) for value in profile["mean"]]
    width = float(reference["geometry_m"]["width"])
    wall_band = 0.15 * width
    core_min = 0.35 * width
    core_max = 0.65 * width
    wall_values = [value for position, value in zip(x, mean) if position <= wall_band or position >= width - wall_band]
    core_values = [value for position, value in zip(x, mean) if core_min <= position <= core_max]
    if not wall_values or not core_values:
        return {"wall_to_core_ratio": 1.0, "core_mean": 0.0, "wall_mean": 0.0}
    core_mean = sum(core_values) / len(core_values)
    wall_mean = sum(wall_values) / len(wall_values)
    return {
        "wall_to_core_ratio": wall_mean / max(abs(core_mean), 1.0e-9),
        "core_mean": core_mean,
        "wall_mean": wall_mean,
    }


def filtered_local_summary(reference: dict[str, Any]) -> dict[str, Any]:
    geometry = reference["geometry_m"]
    width = float(geometry["width"])
    depth = float(geometry["depth"])
    height = float(geometry["height"])
    flatness_proxy = clamp(1.0 - depth / max(width, 1.0e-9), 0.0, 1.0)
    gas_wall = profile_wall_summary(reference, "gas_holdup_z0p25")
    velocity_wall = profile_wall_summary(reference, "liquid_velocity_z0p25")
    wall_indicator = clamp(
        0.55 * clamp(gas_wall["wall_to_core_ratio"] - 0.85, 0.0, 1.0)
        + 0.45 * clamp(abs(velocity_wall["wall_mean"]) / max(abs(velocity_wall["core_mean"]), 1.0e-6), 0.0, 1.5),
        0.0,
        1.0,
    )

    sections: list[dict[str, float]] = []
    ordered_sections = sorted(reference["mass_transfer"]["section_outputs"].items(), key=lambda item: section_coordinate(item[0]))
    for name, values in ordered_sections:
        y_m = section_coordinate(name)
        distributor_indicator = math.exp(-max(y_m, 0.0) / max(0.10, 0.25 * height))
        alpha_g = float(values["gas_holdup"])
        d32_m = float(values["d32_m"])
        slip_m_per_s = float(values["slip_velocity_m_per_s"])
        eo = eotvos_number(d32_m)
        re = reynolds_number(d32_m, slip_m_per_s)
        deformation = clamp((eo - 1.0) / 2.8, 0.0, 1.0)
        slip_indicator = clamp((abs(slip_m_per_s) - 0.18) / 0.10, 0.0, 1.0)
        holdup_indicator = clamp(alpha_g / 0.012, 0.0, 1.3)
        contamination = clamp(
            0.22 * holdup_indicator
            + 0.22 * slip_indicator
            + 0.18 * deformation
            + 0.18 * distributor_indicator
            + 0.12 * wall_indicator
            + 0.08 * flatness_proxy,
            0.0,
            1.0,
        )
        mobility = clamp(1.0 - contamination, 0.0, 1.0)
        sections.append(
            {
                "section_name": name,
                "y_m": y_m,
                "gas_holdup": alpha_g,
                "d32_m": d32_m,
                "slip_velocity_m_per_s": slip_m_per_s,
                "eotvos_number": eo,
                "reynolds_number": re,
                "deformation_indicator": deformation,
                "distributor_indicator": distributor_indicator,
                "wall_indicator": wall_indicator,
                "raw_contamination_indicator": contamination,
                "raw_mobility_indicator": mobility,
            }
        )

    filtered_contamination: list[float] = []
    for index, section in enumerate(sections):
        previous_value = sections[index - 1]["raw_contamination_indicator"] if index > 0 else section["raw_contamination_indicator"]
        next_value = sections[index + 1]["raw_contamination_indicator"] if index + 1 < len(sections) else section["raw_contamination_indicator"]
        filtered = clamp(0.25 * previous_value + 0.50 * section["raw_contamination_indicator"] + 0.25 * next_value, 0.0, 1.0)
        section["filtered_contamination_indicator"] = filtered
        section["filtered_mobility_indicator"] = clamp(1.0 - filtered, 0.0, 1.0)
        filtered_contamination.append(filtered)

    weights = [max(section["gas_holdup"], 1.0e-6) for section in sections]
    weight_sum = sum(weights)
    normalized = [weight / max(weight_sum, 1.0e-12) for weight in weights]

    def weighted_mean(key: str) -> float:
        return sum(weight * float(section[key]) for weight, section in zip(normalized, sections))

    return {
        "flatness_proxy": flatness_proxy,
        "wall_profile_summary": {
            "gas_holdup_z0p25": gas_wall,
            "liquid_velocity_z0p25": velocity_wall,
            "wall_indicator": wall_indicator,
        },
        "sections": sections,
        "weighted_means": {
            "contamination_indicator": weighted_mean("filtered_contamination_indicator"),
            "mobility_indicator": weighted_mean("filtered_mobility_indicator"),
            "deformation_indicator": weighted_mean("deformation_indicator"),
            "distributor_indicator": weighted_mean("distributor_indicator"),
            "wall_indicator": wall_indicator,
        },
    }


def continuation_config(reference: dict[str, Any]) -> dict[str, Any]:
    summary = filtered_local_summary(reference)
    means = summary["weighted_means"]
    contamination = float(means["contamination_indicator"])
    mobility = float(means["mobility_indicator"])
    deformation = float(means["deformation_indicator"])
    distributor = float(means["distributor_indicator"])
    wall_indicator = float(means["wall_indicator"])
    pbm = reference["population_balance"]
    distributor_model = reference.get("distributor_model", {})

    prior_median_m = clamp(
        float(pbm["prior_median_m"]) * (1.0 + 0.018 * contamination + 0.010 * wall_indicator),
        0.00395,
        0.00415,
    )
    prior_gsd = clamp(float(pbm["prior_geometric_standard_deviation"]) + 0.010 * contamination, 1.12, 1.16)
    breakup = clamp(float(pbm["breakup_efficiency_multiplier"]) - 0.020 * contamination, 0.74, 0.79)
    coalescence = clamp(float(pbm["coalescence_efficiency_multiplier"]) + 0.025 * contamination, 1.25, 1.30)
    td_sigma = clamp(float(reference["turbulent_dispersion_sigmas"][0]) - 0.035 * contamination - 0.010 * wall_indicator, 0.78, 0.85)
    source_core_fraction = clamp(float(distributor_model.get("effective_core_fraction", 0.34)) + 0.020 * distributor, 0.34, 0.40)
    source_edge_ratio = clamp(float(distributor_model.get("edge_to_core_velocity_ratio", 0.70)) + 0.020 * (1.0 - mobility) - 0.015 * distributor, 0.68, 0.78)
    source_skew = clamp(float(distributor_model.get("left_right_skew", 0.0)), -0.05, 0.05)

    return {
        "method_family": "Filtered local contamination-aware lift/BIT continuation",
        "reference_run_id": reference["run_id"],
        "implementation_mode": (
            "bounded local/classwise continuation using Tomiyama lift and wall response, "
            "with a filtered contamination indicator used only to set admissible BIT and inlet parameters"
        ),
        "filtered_local_summary": summary,
        "effective_parameters": {
            "drag_model": "IshiiZuber",
            "drag_interpretation": "retained drag law preserved because no stronger drag change was justified by the current evidence",
            "lift_model": "Tomiyama",
            "wall_model": "Tomiyama",
            "prior_median_m": prior_median_m,
            "prior_geometric_standard_deviation": prior_gsd,
            "breakup_efficiency_multiplier": breakup,
            "coalescence_efficiency_multiplier": coalescence,
            "td_sigma": td_sigma,
            "source_core_fraction": source_core_fraction,
            "source_edge_ratio": source_edge_ratio,
            "source_skew": source_skew,
        },
        "structural_continuation": {
            "mesh_cells": [12, 60, 3],
            "end_time_s": 22.0,
            "time_step_schedule": "1.0:0.0008,6.0:0.0022,22.0:0.0030",
            "field_write_interval_s": 0.5,
            "holdup_write_interval_s": 0.25,
            "target_max_co": 0.22,
            "primary_window_s": [10.0, 15.0],
            "long_window_s": [14.0, 20.0],
        },
    }


def run_case(config: dict[str, Any], run_script: Path) -> str:
    effective = config["effective_parameters"]
    structural = config["structural_continuation"]
    env = os.environ.copy()
    env.update(
        {
            "RUN_PREFIX": "fclbit_tpbm_g1",
            "CASE_KIND": "novel",
            "METHOD_LABEL": (
                "Filtered local contamination-aware lift/BIT continuation "
                "(Tomiyama lift and wall response with bounded BIT filtering)"
            ),
            "DRAG_MODEL": effective["drag_model"],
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


def inject_metadata(run_id: str, config: dict[str, Any]) -> None:
    for suffix in ("prediction", "analysis"):
        path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_{suffix}.json"
        payload = load_json(path)
        payload["filtered_local_continuation"] = config
        write_json(path, payload)
    write_json(PROJECT_ROOT / "results" / "processed" / f"{run_id}_filtered_local_config.json", config)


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


def comparison_payload(reference_direct: dict[str, Any], new_direct: dict[str, Any], reference_long: dict[str, Any], new_long: dict[str, Any]) -> dict[str, Any]:
    def compare(lhs: dict[str, Any], rhs: dict[str, Any]) -> dict[str, Any]:
        return {
            "reference_run_id": lhs["run_id"],
            "challenger_run_id": rhs["run_id"],
            "reference_score": float(lhs["final_ranking_score"]),
            "challenger_score": float(rhs["final_ranking_score"]),
            "reference_bulk_relative_error": float(lhs["bulk_holdup"]["relative_error"]),
            "challenger_bulk_relative_error": float(rhs["bulk_holdup"]["relative_error"]),
            "reference_gas_ipe": float(lhs["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "challenger_gas_ipe": float(rhs["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "reference_velocity_ipe": float(lhs["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            "challenger_velocity_ipe": float(rhs["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            "reference_admissible": bool(lhs["feasibility_gate"]["admissible"]),
            "challenger_admissible": bool(rhs["feasibility_gate"]["admissible"]),
            "challenger_beats_reference": (
                bool(rhs["feasibility_gate"]["admissible"])
                and bool(lhs["feasibility_gate"]["admissible"])
                and float(rhs["final_ranking_score"]) < float(lhs["final_ranking_score"])
            ),
        }

    return {
        "same_basis_10_15": compare(reference_direct, new_direct),
        "long_window_14_20": compare(reference_long, new_long),
    }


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
    args = parser.parse_args()

    reference_analysis_path = Path(args.reference_analysis).resolve()
    reference_prediction_path = Path(args.reference_prediction).resolve()
    run_script = Path(args.run_script).resolve()

    reference = load_json(reference_analysis_path)
    config = continuation_config(reference)
    run_id = run_case(config, run_script)
    inject_metadata(run_id, config)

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

    comparison = comparison_payload(
        load_json(reference_direct_path),
        load_json(new_analysis_path),
        load_json(reference_long_path),
        load_json(new_long_path),
    )
    comparison["challenger_run_id"] = run_id
    comparison["reference_run_id"] = reference["run_id"]
    comparison["filtered_local_continuation"] = config
    write_json(PROJECT_ROOT / "results" / "summaries" / f"{run_id}_vs_{reference['run_id']}.json", comparison)
    print(run_id)


if __name__ == "__main__":
    main()
