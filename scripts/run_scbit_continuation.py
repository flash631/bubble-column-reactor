#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WATER_KINEMATIC_VISCOSITY = 1.0e-6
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


def reynolds_number(diameter_m: float, slip_m_per_s: float) -> float:
    return abs(slip_m_per_s) * diameter_m / WATER_KINEMATIC_VISCOSITY


def mobility_summary(reference: dict[str, Any]) -> dict[str, Any]:
    geometry = reference["geometry_m"]
    height = float(geometry["height"])
    flatness_proxy = clamp(1.0 - float(geometry["depth"]) / max(float(geometry["width"]), 1.0e-9), 0.0, 1.0)
    sections = []
    weights = []
    for name, values in reference["mass_transfer"]["section_outputs"].items():
        z_m = section_coordinate(name)
        distributor_indicator = math.exp(-max(z_m, 0.0) / max(0.12, 0.25 * height))
        alpha_g = float(values["gas_holdup"])
        d32_m = float(values["d32_m"])
        slip_m_per_s = float(values["slip_velocity_m_per_s"])
        eo = eotvos_number(d32_m)
        re = reynolds_number(d32_m, slip_m_per_s)
        deformation = clamp((eo - 1.0) / 2.5, 0.0, 1.0)
        reynolds_indicator = clamp((re - 450.0) / 700.0, 0.0, 1.0)
        contamination = clamp(0.25 + 0.55 * reynolds_indicator + 0.20 * alpha_g / 0.012, 0.0, 1.0)
        mobility = clamp(
            1.0
            - (
                0.40 * contamination
                + 0.25 * deformation
                + 0.20 * distributor_indicator
                + 0.15 * flatness_proxy
            ),
            0.0,
            1.0,
        )
        weight = max(alpha_g, 1.0e-6)
        sections.append(
            {
                "section_name": name,
                "z_m": z_m,
                "gas_holdup": alpha_g,
                "d32_m": d32_m,
                "slip_velocity_m_per_s": slip_m_per_s,
                "eotvos_number": eo,
                "reynolds_number": re,
                "deformation_indicator": deformation,
                "contamination_indicator": contamination,
                "distributor_indicator": distributor_indicator,
                "mobility_indicator": mobility,
            }
        )
        weights.append(weight)
    weight_sum = sum(weights)
    normalized = [weight / max(weight_sum, 1.0e-12) for weight in weights]

    def weighted_mean(key: str) -> float:
        return sum(weight * float(section[key]) for weight, section in zip(normalized, sections))

    return {
        "flatness_proxy": flatness_proxy,
        "sections": sections,
        "weighted_means": {
            "mobility_indicator": weighted_mean("mobility_indicator"),
            "deformation_indicator": weighted_mean("deformation_indicator"),
            "contamination_indicator": weighted_mean("contamination_indicator"),
            "distributor_indicator": weighted_mean("distributor_indicator"),
        },
    }


def scbit_config(reference: dict[str, Any]) -> dict[str, Any]:
    summary = mobility_summary(reference)
    mean_terms = summary["weighted_means"]
    mobility = float(mean_terms["mobility_indicator"])
    deformation = float(mean_terms["deformation_indicator"])
    distributor = float(mean_terms["distributor_indicator"])
    pbm = reference["population_balance"]

    prior_median_m = clamp(float(pbm["prior_median_m"]) * (1.0 + 0.025 * (1.0 - mobility) + 0.010 * distributor), 0.00395, 0.00408)
    prior_gsd = clamp(float(pbm["prior_geometric_standard_deviation"]) + 0.040 * (1.0 - mobility) + 0.010 * deformation, 1.13, 1.18)
    breakup = clamp(float(pbm["breakup_efficiency_multiplier"]) - 0.030 * (1.0 - mobility), 0.74, 0.80)
    coalescence = clamp(float(pbm["coalescence_efficiency_multiplier"]) + 0.040 * (1.0 - mobility), 1.25, 1.30)
    lift_coeff = clamp(float(reference["lift_coefficients"][0]) - 0.015 * (1.0 - mobility) - 0.005 * deformation, 0.075, 0.090)
    td_sigma = clamp(float(reference["turbulent_dispersion_sigmas"][0]) - 0.050 * (1.0 - mobility) + 0.015 * deformation, 0.78, 0.85)
    source_core_fraction = clamp(0.34 + 0.060 * distributor + 0.030 * (1.0 - mobility), 0.34, 0.42)
    source_edge_ratio = clamp(0.94 - 0.080 * distributor + 0.040 * mobility, 0.86, 0.96)

    return {
        "method_family": "HB-URCAPA-TPBM-SCBIT",
        "implementation_mode": (
            "workflow-layer adaptive continuation with section-wise mobility indicator "
            "collapsed into one effective closure and inlet state"
        ),
        "reference_run_id": reference["run_id"],
        "mobility_summary": summary,
        "effective_parameters": {
            "drag_model": "IshiiZuber",
            "drag_interpretation": "PBM-conditioned effective drag via retained drag law and adapted inlet bubble scale",
            "prior_median_m": prior_median_m,
            "prior_geometric_standard_deviation": prior_gsd,
            "breakup_efficiency_multiplier": breakup,
            "coalescence_efficiency_multiplier": coalescence,
            "lift_coefficient": lift_coeff,
            "td_sigma": td_sigma,
            "source_core_fraction": source_core_fraction,
            "source_edge_ratio": source_edge_ratio,
            "source_skew": 0.0,
        },
        "structural_continuation": {
            "mesh_cells": [12, 60, 4],
            "end_time_s": 22.0,
            "time_step_schedule": "1.0:0.0010,6.0:0.0025,22.0:0.0030",
            "target_max_co": 0.25,
            "primary_window_s": [10.0, 15.0],
            "long_window_s": [14.0, 20.0],
        },
    }


def run_scbit_case(config: dict[str, Any], run_script: Path) -> str:
    effective = config["effective_parameters"]
    structural = config["structural_continuation"]
    env = os.environ.copy()
    env.update(
        {
            "RUN_PREFIX": "scbit_tpbm_e1",
            "CASE_KIND": "novel",
            "METHOD_LABEL": (
                "HB-URCAPA-TPBM-SCBIT workflow-layer continuation "
                "(effective mobility-conditioned closure and distributor-aware inlet)"
            ),
            "PBM_PRIOR_MEDIAN_M": f"{effective['prior_median_m']:.8f}",
            "PBM_PRIOR_GEO_SIGMA": f"{effective['prior_geometric_standard_deviation']:.4f}",
            "PBM_BREAKUP_EFFICIENCY_MULTIPLIER": f"{effective['breakup_efficiency_multiplier']:.4f}",
            "PBM_COALESCENCE_EFFICIENCY_MULTIPLIER": f"{effective['coalescence_efficiency_multiplier']:.4f}",
            "LIFT_COEFF": f"{effective['lift_coefficient']:.4f}",
            "TD_SIGMA": f"{effective['td_sigma']:.4f}",
            "DISTRIBUTOR_SOURCE_MODE": "reduced_multi_source",
            "SOURCE_CORE_FRACTION": f"{effective['source_core_fraction']:.4f}",
            "SOURCE_EDGE_RATIO": f"{effective['source_edge_ratio']:.4f}",
            "SOURCE_SKEW": f"{effective['source_skew']:.4f}",
            "CELLS_X": str(structural["mesh_cells"][0]),
            "CELLS_Y": str(structural["mesh_cells"][1]),
            "CELLS_Z": str(structural["mesh_cells"][2]),
            "END_TIME_S": f"{structural['end_time_s']:.1f}",
            "FIELD_WRITE_INTERVAL_S": "1.0",
            "HOLDUP_WRITE_INTERVAL_S": "0.5",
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
        payload["adaptive_closure_model"] = config
        write_json(path, payload)
    write_json(PROJECT_ROOT / "results" / "processed" / f"{run_id}_scbit_config.json", config)


def reanalyze(prediction_path: Path, output_path: Path, metrics_path: Path, avg_start: float, avg_end: float, tag: str) -> None:
    subprocess.run(
        [
            "python",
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
            "reference_gas_ipe": float(lhs["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"]),
            "challenger_gas_ipe": float(rhs["profiles"]["gas_holdup_z0p25"]["integrated_profile_error"]),
            "reference_velocity_ipe": float(lhs["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"]),
            "challenger_velocity_ipe": float(rhs["profiles"]["liquid_velocity_z0p25"]["integrated_profile_error"]),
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
    config = scbit_config(reference)
    run_id = run_scbit_case(config, run_script)
    inject_metadata(run_id, config)

    new_prediction_path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_prediction.json"
    new_analysis_path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_analysis.json"

    reference_direct_path = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg10_15_analysis.json"
    reference_direct_metrics = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg10_15_metrics.json"
    reanalyze(reference_prediction_path, reference_direct_path, reference_direct_metrics, 10.0, 15.0, "avg10_15")

    reference_long_path = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg14_20_analysis.json"
    reference_long_metrics = PROJECT_ROOT / "results" / "sensitivity" / f"{reference['run_id']}_avg14_20_metrics.json"
    reanalyze(reference_prediction_path, reference_long_path, reference_long_metrics, 14.0, 20.0, "avg14_20")

    new_long_path = PROJECT_ROOT / "results" / "sensitivity" / f"{run_id}_avg14_20_analysis.json"
    new_long_metrics = PROJECT_ROOT / "results" / "sensitivity" / f"{run_id}_avg14_20_metrics.json"
    reanalyze(new_prediction_path, new_long_path, new_long_metrics, 14.0, 20.0, "avg14_20")

    comparison = comparison_payload(
        load_json(reference_direct_path),
        load_json(new_analysis_path),
        load_json(reference_long_path),
        load_json(new_long_path),
    )
    comparison["challenger_run_id"] = run_id
    comparison["reference_run_id"] = reference["run_id"]
    comparison["adaptive_closure_model"] = config
    write_json(PROJECT_ROOT / "results" / "summaries" / f"{run_id}_vs_{reference['run_id']}.json", comparison)
    print(run_id)


if __name__ == "__main__":
    main()
