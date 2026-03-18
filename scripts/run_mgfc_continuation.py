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
SURFACE_TENSION = 0.07
RHO_L = 1000.0
RHO_G = 1.2
KINEMATIC_VISCOSITY = 1.0e-6
GRAVITY = 9.81
METHOD_FAMILY_NAME = "HB-URCAPA-TPBM-PACFFC"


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


def eotvos_number(diameter_m: float) -> float:
    return max(0.0, GRAVITY * (RHO_L - RHO_G) * diameter_m**2 / SURFACE_TENSION)


def reynolds_number(diameter_m: float, slip_m_per_s: float) -> float:
    return max(0.0, slip_m_per_s * diameter_m / KINEMATIC_VISCOSITY)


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


def morphology_summary(reference: dict[str, Any]) -> dict[str, Any]:
    geometry = reference["geometry_m"]
    height = float(geometry["height"])
    width = float(geometry["width"])
    depth = float(geometry["depth"])
    mesh_cells = reference.get("mesh_cells", [12, 60, 2])
    spanwise_cells = int(mesh_cells[2]) if len(mesh_cells) >= 3 else 1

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
    wall_indicator_global = clamp(
        0.40 * abs(gas_asymmetry) + 0.25 * clamp(edge_gas_excess, 0.0, 1.0) + 0.35 * velocity_wall_ratio / 2.5,
        0.0,
        1.0,
    )

    confinement_indicator = clamp(1.0 - depth / max(width, 1.0e-9), 0.0, 1.0)
    spanwise_reduction_indicator = clamp(1.0 - min(spanwise_cells / 4.0, 1.0), 0.0, 1.0)

    ordered_sections = sorted(
        reference["mass_transfer"]["section_outputs"].items(),
        key=lambda item: section_coordinate(item[0]),
    )
    diameters = [float(item[1]["d32_m"]) for item in ordered_sections]
    slips = [float(item[1]["slip_velocity_m_per_s"]) for item in ordered_sections]
    holdups = [float(item[1]["gas_holdup"]) for item in ordered_sections]
    interfacial_areas = [float(item[1]["interfacial_area_m2_per_m3"]) for item in ordered_sections]

    diameter_clean = clamp(min(diameters) * 0.96, 0.00355, 0.00395)
    diameter_contaminated = clamp(max(diameters) * 1.02, 0.00410, 0.00455)
    slip_clean = clamp(min(slips) - 0.010, 0.17, 0.20)
    slip_contaminated = clamp(max(slips) + 0.015, 0.22, 0.26)
    holdup_contaminated = clamp(max(holdups) * 1.08, 0.010, 0.013)

    raw_sum = 0.0
    regularized_sum = 0.0
    distributor_sum = 0.0
    top_sum = 0.0
    weight_total = 0.0
    sections: list[dict[str, float]] = []
    for name, values in ordered_sections:
        y_m = section_coordinate(name)
        diameter = float(values["d32_m"])
        slip = float(values["slip_velocity_m_per_s"])
        holdup = float(values["gas_holdup"])
        interfacial_area = float(values["interfacial_area_m2_per_m3"])
        eo = eotvos_number(diameter)
        re = reynolds_number(diameter, slip)
        alpha_indicator = clamp(holdup / max(holdup_contaminated, 1.0e-9), 0.0, 1.0)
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
        distributor_indicator = clamp(1.0 - y_m / max(0.24 * height, 1.0e-9), 0.0, 1.0)
        top_indicator = clamp((y_m - 0.60 * height) / max(0.40 * height, 1.0e-9), 0.0, 1.0)
        raw_morph = clamp(
            0.26 * alpha_indicator
            + 0.24 * diameter_indicator
            + 0.18 * slip_indicator
            + 0.14 * distributor_indicator
            + 0.10 * confinement_indicator
            + 0.08 * spanwise_reduction_indicator,
            0.0,
            1.0,
        )
        regularization_target = clamp(
            0.55 * alpha_indicator + 0.25 * diameter_indicator + 0.20 * slip_indicator,
            0.0,
            1.0,
        )
        weight = max(interfacial_area * max(holdup, 1.0e-6), 1.0e-6)
        raw_sum += weight * raw_morph
        regularized_sum += weight * regularization_target
        distributor_sum += weight * distributor_indicator
        top_sum += weight * top_indicator
        weight_total += weight
        sections.append(
            {
                "section_name": name,
                "y_m": y_m,
                "gas_holdup": holdup,
                "d32_m": diameter,
                "slip_velocity_m_per_s": slip,
                "interfacial_area_m2_per_m3": interfacial_area,
                "eotvos_number": eo,
                "reynolds_number": re,
                "alpha_indicator": alpha_indicator,
                "diameter_indicator": diameter_indicator,
                "slip_indicator": slip_indicator,
                "distributor_indicator": distributor_indicator,
                "top_indicator": top_indicator,
                "raw_morph_indicator": raw_morph,
                "regularization_target": regularization_target,
            }
        )

    weighted_raw_morph = raw_sum / max(weight_total, 1.0e-12)
    weighted_regularization = regularized_sum / max(weight_total, 1.0e-12)
    distributor_weighted = distributor_sum / max(weight_total, 1.0e-12)
    top_weighted = top_sum / max(weight_total, 1.0e-12)
    return {
        "sections": sections,
        "weighted_raw_morph": weighted_raw_morph,
        "weighted_regularization": weighted_regularization,
        "distributor_weighted": distributor_weighted,
        "top_weighted": top_weighted,
        "wall_indicator_global": wall_indicator_global,
        "gas_profile_asymmetry": gas_asymmetry,
        "edge_gas_excess": edge_gas_excess,
        "velocity_wall_ratio": velocity_wall_ratio,
        "confinement_indicator": confinement_indicator,
        "spanwise_reduction_indicator": spanwise_reduction_indicator,
        "diameter_clean_m": diameter_clean,
        "diameter_contaminated_m": diameter_contaminated,
        "slip_clean_m_per_s": slip_clean,
        "slip_contaminated_m_per_s": slip_contaminated,
        "holdup_contaminated": holdup_contaminated,
    }


def pressure_cap_penalty(predicted_ratio: float) -> float:
    if 0.85 <= predicted_ratio <= 1.10:
        return 0.0
    distance = 0.85 - predicted_ratio if predicted_ratio < 0.85 else predicted_ratio - 1.10
    return (distance / 0.10) ** 2


def candidate_family() -> list[dict[str, Any]]:
    return [
        {
            "candidate_id": "mgfc_primary",
            "run_prefix": "mgfc_tpbm_m1",
            "variant": "primary",
            "morph_gain": 0.82,
            "bundle_bias": 0.54,
            "shape_gain": 0.18,
            "filter_strength": 0.14,
        },
        {
            "candidate_id": "mgfc_low_filter",
            "run_prefix": "mgfc_tpbm_m1",
            "variant": "primary",
            "morph_gain": 0.76,
            "bundle_bias": 0.48,
            "shape_gain": 0.16,
            "filter_strength": 0.10,
        },
        {
            "candidate_id": "mgfc_balance_shift",
            "run_prefix": "mgfc_tpbm_m1",
            "variant": "primary",
            "morph_gain": 0.80,
            "bundle_bias": 0.58,
            "shape_gain": 0.20,
            "filter_strength": 0.12,
        },
        {
            "candidate_id": "mgfc_structural_fallback",
            "run_prefix": "mgfc_tpbm_m2",
            "variant": "fallback",
            "morph_gain": 0.84,
            "bundle_bias": 0.56,
            "shape_gain": 0.22,
            "filter_strength": 0.20,
        },
    ]


def prescreener_candidates(reference: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    base_bulk = float(reference["bulk_holdup"]["relative_error"])
    base_gas = float(reference["primary_direct_metrics"]["gas_profile_integrated_error"])
    base_velocity = float(reference["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    base_pressure_ratio = float(reference.get("pressure_signal", {}).get("mean_pressure_scale_ratio", 1.0))
    base_td = float(reference["turbulent_dispersion_sigmas"][0])
    base_lift = float(reference["lift_coefficients"][0])
    center = {"morph_gain": 0.80, "bundle_bias": 0.54, "shape_gain": 0.18, "filter_strength": 0.14}
    scales = {"morph_gain": 0.08, "bundle_bias": 0.08, "shape_gain": 0.06, "filter_strength": 0.06}

    evaluated: list[dict[str, Any]] = []
    for spec in candidate_family():
        filtered_weight = clamp(
            (1.0 - spec["filter_strength"]) * summary["weighted_raw_morph"]
            + spec["filter_strength"] * summary["weighted_regularization"],
            0.0,
            1.0,
        )
        bundle_weight = clamp(
            spec["bundle_bias"] * filtered_weight
            + 0.10 * summary["top_weighted"]
            + 0.06 * summary["wall_indicator_global"]
            - 0.04 * spec["filter_strength"],
            0.08,
            0.40,
        )
        chi_gain = clamp(0.90 + 0.16 * spec["morph_gain"] * filtered_weight, 0.90, 1.02)
        shape_response_scale = clamp(1.0 + spec["shape_gain"] * filtered_weight, 1.02, 1.12)
        clean_lower = clamp((1.0 - bundle_weight) * 0.92 + bundle_weight * 0.90, 0.89, 0.92)
        contaminated_upper = clamp((1.0 - bundle_weight) * 1.04 + bundle_weight * 1.08, 1.04, 1.10)
        lift_coeff = clamp((1.0 - bundle_weight) * 0.100 + bundle_weight * 0.088 + 0.01 * spec["filter_strength"], 0.090, 0.100)
        td_sigma = clamp((1.0 - bundle_weight) * 0.86 + bundle_weight * 0.82 + 0.03 * spec["filter_strength"], 0.83, 0.87)
        predicted_bulk = base_bulk - 0.42 * bundle_weight - 0.06 * spec["shape_gain"] + 0.08 * spec["filter_strength"]
        predicted_gas = base_gas - 0.08 * bundle_weight - 0.015 * spec["shape_gain"] + 0.010 * spec["filter_strength"]
        predicted_velocity = (
            base_velocity
            + 0.30 * bundle_weight
            - 12.0 * (lift_coeff - base_lift)
            - 2.0 * (td_sigma - base_td)
            + 0.04 * summary["confinement_indicator"]
        )
        predicted_pressure_ratio = base_pressure_ratio + 0.06 * bundle_weight - 0.03 * spec["filter_strength"]
        pressure_penalty = pressure_cap_penalty(predicted_pressure_ratio)
        prior_penalty = sum(
            ((spec[key] - center[key]) / scales[key]) ** 2
            for key in center
        )
        objective = (
            1.0 * predicted_gas
            + 0.95 * predicted_velocity
            + 0.18 * predicted_bulk
            + 0.10 * pressure_penalty
            + 0.04 * prior_penalty
        )
        evaluated.append(
            {
                **spec,
                "filtered_morph_weight": filtered_weight,
                "bundle_weight": bundle_weight,
                "chi_gain": chi_gain,
                "shape_response_scale": shape_response_scale,
                "clean_lower_fraction_of_ishii": clean_lower,
                "contaminated_upper_fraction_of_ishii": contaminated_upper,
                "lift_coefficient": lift_coeff,
                "td_sigma": td_sigma,
                "predicted_bulk_relative_error": predicted_bulk,
                "predicted_gas_ipe": predicted_gas,
                "predicted_velocity_ipe": predicted_velocity,
                "predicted_pressure_scale_ratio": predicted_pressure_ratio,
                "pressure_penalty": pressure_penalty,
                "prior_penalty": prior_penalty,
                "screening_objective": objective,
            }
        )

    evaluated.sort(key=lambda item: (float(item["screening_objective"]), float(item["predicted_velocity_ipe"])))
    return {
        "method_family": METHOD_FAMILY_NAME,
        "reference_run_id": reference["run_id"],
        "indicator_summary": summary,
        "base_reference_metrics": {
            "bulk_relative_error": base_bulk,
            "gas_ipe": base_gas,
            "velocity_ipe": base_velocity,
            "pressure_scale_ratio": base_pressure_ratio,
            "final_ranking_score": float(reference["final_ranking_score"]),
        },
        "screening_notice": (
            "The PACFFC prescreener is a transparent low-dimensional proxy. It blends a recirculation-preserving clean bundle "
            "and a contamination-aware filtered bundle, while pressure enters only as a capped secondary penalty."
        ),
        "evaluated_candidates": evaluated,
        "shortlist": [item["candidate_id"] for item in evaluated[:2]],
    }


def branch_config(reference: dict[str, Any], prescreener: dict[str, Any], variant: str) -> dict[str, Any]:
    wanted = "mgfc_primary" if variant == "primary" else "mgfc_structural_fallback"
    candidate = next((item for item in prescreener["evaluated_candidates"] if item["candidate_id"] == wanted), prescreener["evaluated_candidates"][0])
    summary = prescreener["indicator_summary"]
    pbm = reference["population_balance"]
    reference_mesh = reference.get("mesh_cells", [12, 60, 2])
    reference_spanwise_cells = int(reference_mesh[2]) if len(reference_mesh) >= 3 else 2
    primary_spanwise_cells = max(2, reference_spanwise_cells)
    fallback_spanwise_cells = max(primary_spanwise_cells, 3)

    return {
        "variant": variant,
        "selected_candidate": candidate,
        "method_family": METHOD_FAMILY_NAME,
        "reference_run_id": reference["run_id"],
        "implementation_mode": (
            "Pressure-anchored contamination-aware filtered continuation with a local drag blend and a global two-bundle lift/TD continuation. "
            "The bounded latent contamination and morphology indicator is inferred from retained PBM-conditioned section descriptors rather than from a new multifield solve."
        ),
        "literature_basis": [
            "10.1016/j.cherd.2024.04.026",
            "10.1016/j.cherd.2025.07.015",
            "10.1016/j.ijmultiphaseflow.2025.105173",
            "10.1007/s42757-025-0241-6",
            "10.1021/acsengineeringau.5c00101",
            "10.1021/acsengineeringau.5c00090",
            "10.1016/j.ijmultiphaseflow.2024.104969"
        ],
        "morphology_indicator_summary": summary,
        "effective_parameters": {
            "drag_model": "contaminationMorphologyBlend",
            "drag_extra_libs": ["liblocalContaminationDrag.so"],
            "drag_A": 24.0,
            "diameter_clean_m": summary["diameter_clean_m"],
            "diameter_contaminated_m": summary["diameter_contaminated_m"],
            "slip_clean_m_per_s": summary["slip_clean_m_per_s"],
            "slip_contaminated_m_per_s": summary["slip_contaminated_m_per_s"],
            "alpha_contaminated": summary["holdup_contaminated"],
            "eotvos_clean": 1.0,
            "eotvos_contaminated": 4.0,
            "wall_band_fraction": 0.18,
            "distributor_decay_fraction": 0.22,
            "free_surface_band_fraction": 0.14 if variant == "primary" else 0.16,
            "clean_lower_fraction_of_ishii": candidate["clean_lower_fraction_of_ishii"],
            "contaminated_upper_fraction_of_ishii": candidate["contaminated_upper_fraction_of_ishii"],
            "chi_gain": candidate["chi_gain"],
            "shape_response_scale": candidate["shape_response_scale"],
            "filter_strength": candidate["filter_strength"],
            "filter_cell_ratio_threshold": 1.10,
            "filter_cell_ratio_full": 0.78 if variant == "primary" and primary_spanwise_cells <= 2 else 0.86 if variant == "primary" else 0.88,
            "lift_model": "constantCoefficient",
            "lift_coefficient": candidate["lift_coefficient"],
            "wall_model": "none",
            "td_sigma": candidate["td_sigma"],
            "prior_median_m": float(pbm["prior_median_m"]),
            "prior_geometric_standard_deviation": float(pbm["prior_geometric_standard_deviation"]),
            "breakup_efficiency_multiplier": float(pbm["breakup_efficiency_multiplier"]),
            "coalescence_efficiency_multiplier": float(pbm["coalescence_efficiency_multiplier"]),
        },
        "bundle_definition": {
            "clean_bundle": {
                "lift_coefficient": 0.10,
                "td_sigma": 0.86,
                "clean_lower_fraction_of_ishii": 0.92,
                "contaminated_upper_fraction_of_ishii": 1.04,
            },
            "contaminated_bundle": {
                "lift_coefficient": 0.088,
                "td_sigma": 0.82,
                "clean_lower_fraction_of_ishii": 0.90,
                "contaminated_upper_fraction_of_ishii": 1.08,
            },
            "selected_bundle_weight": candidate["bundle_weight"],
        },
        "pressure_rule": {
            "description": "Pressure is used only as a capped secondary penalty in the prescreener and never as a winner-defining term.",
            "predicted_pressure_scale_ratio": candidate["predicted_pressure_scale_ratio"],
            "pressure_penalty": candidate["pressure_penalty"],
        },
        "structural_continuation": {
            "run_prefix": candidate["run_prefix"],
            "mesh_cells": [12, 60, primary_spanwise_cells] if variant == "primary" else [12, 60, fallback_spanwise_cells],
            "end_time_s": 20.0 if variant == "primary" else 22.0,
            "time_step_schedule": "1.0:0.0010,6.0:0.0030,20.0:0.0050" if variant == "primary" else "1.0:0.0008,6.0:0.0025,22.0:0.0040",
            "field_write_interval_s": 0.50,
            "holdup_write_interval_s": 0.25,
            "target_max_co": 0.28 if variant == "primary" else 0.24,
            "primary_window_s": [10.0, 15.0],
            "long_window_s": [14.0, 20.0],
            "method_suffix": "primary benchmark-matched challenger" if variant == "primary" else "single structural fallback",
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
            "METHOD_LABEL": f"{METHOD_FAMILY_NAME} ({structural['method_suffix']})",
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
            "DRAG_FREE_SURFACE_BAND_FRACTION": f"{effective['free_surface_band_fraction']:.3f}",
            "DRAG_CLEAN_LOWER_FRACTION": f"{effective['clean_lower_fraction_of_ishii']:.4f}",
            "DRAG_CONTAMINATED_UPPER_FRACTION": f"{effective['contaminated_upper_fraction_of_ishii']:.4f}",
            "DRAG_CHI_GAIN": f"{effective['chi_gain']:.4f}",
            "DRAG_SHAPE_RESPONSE_SCALE": f"{effective['shape_response_scale']:.4f}",
            "DRAG_FILTER_STRENGTH": f"{effective['filter_strength']:.4f}",
            "DRAG_FILTER_CELL_RATIO_THRESHOLD": f"{effective['filter_cell_ratio_threshold']:.4f}",
            "DRAG_FILTER_CELL_RATIO_FULL": f"{effective['filter_cell_ratio_full']:.4f}",
            "LIFT_MODEL": effective["lift_model"],
            "LIFT_COEFF": f"{effective['lift_coefficient']:.4f}",
            "WALL_MODEL": effective["wall_model"],
            "TD_SIGMA": f"{effective['td_sigma']:.4f}",
            "PBM_PRIOR_MEDIAN_M": f"{effective['prior_median_m']:.8f}",
            "PBM_PRIOR_GEO_SIGMA": f"{effective['prior_geometric_standard_deviation']:.4f}",
            "PBM_BREAKUP_EFFICIENCY_MULTIPLIER": f"{effective['breakup_efficiency_multiplier']:.4f}",
            "PBM_COALESCENCE_EFFICIENCY_MULTIPLIER": f"{effective['coalescence_efficiency_multiplier']:.4f}",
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
            "DISTRIBUTOR_SOURCE_MODE": "collapsed_uniform",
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


def circulation_safeguard(reference_case: dict[str, Any], challenger_case: dict[str, Any]) -> dict[str, Any]:
    reference_gas = float(reference_case["primary_direct_metrics"]["gas_profile_integrated_error"])
    challenger_gas = float(challenger_case["primary_direct_metrics"]["gas_profile_integrated_error"])
    reference_velocity = float(reference_case["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    challenger_velocity = float(challenger_case["primary_direct_metrics"]["liquid_velocity_integrated_error"])
    gas_improvement = reference_gas - challenger_gas
    velocity_degradation = challenger_velocity - reference_velocity
    triggered = gas_improvement < 0.02 and velocity_degradation > max(0.20, 0.12 * max(reference_velocity, 1.0e-9))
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
    criterion_2 = (ref_gas - new_gas) > 0.02 and (new_velocity - ref_velocity) < 0.20 and (new_bulk - ref_bulk) < 0.10
    criterion_3 = (ref_bulk - new_bulk) > 0.12 and not safeguard_direct["triggered"] and (new_gas - ref_gas) < 0.03
    criterion_4 = (ref_bulk_long - new_bulk_long) > 0.12 and (ref_gas - new_gas) > 0.01 and not safeguard_direct["triggered"]
    return {
        "criterion_1_score_win": criterion_1,
        "criterion_2_primary_observable_tradeoff": criterion_2,
        "criterion_3_bulk_relief_with_velocity_guard": criterion_3,
        "criterion_4_long_window_bulk_relief": criterion_4,
        "common_window_bulk_relief": ref_bulk - new_bulk,
        "long_window_bulk_relief": ref_bulk_long - new_bulk_long,
        "scientifically_positive": criterion_1 or criterion_2 or criterion_3 or criterion_4,
    }


def inject_metadata(run_id: str, config: dict[str, Any], comparison: dict[str, Any], prescreener: dict[str, Any]) -> None:
    for suffix in ("prediction", "analysis"):
        path = PROJECT_ROOT / "results" / "processed" / f"{run_id}_{suffix}.json"
        payload = load_json(path)
        payload["mgfc_continuation"] = config
        payload["mgfc_prescreener"] = {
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
    parser.add_argument("--run-script", default=str(PROJECT_ROOT / "scripts" / "run_tpbm_dap.sh"))
    parser.add_argument("--build-script", default=str(PROJECT_ROOT / "scripts" / "build_local_drag_model.sh"))
    parser.add_argument("--variant", choices=("primary", "fallback"), default="primary")
    parser.add_argument(
        "--prescreener-output",
        default=str(PROJECT_ROOT / "results" / "processed" / "mgfc_prescreener.json"),
    )
    args = parser.parse_args()

    reference_analysis_path = Path(args.reference_analysis).resolve()
    reference_prediction_path = Path(args.reference_prediction).resolve()
    run_script = Path(args.run_script).resolve()
    build_script = Path(args.build_script).resolve()
    prescreener_output = Path(args.prescreener_output).resolve()

    reference = load_json(reference_analysis_path)
    summary = morphology_summary(reference)
    prescreener = prescreener_candidates(reference, summary)
    write_json(prescreener_output, prescreener)

    config = branch_config(reference, prescreener, args.variant)
    build_local_drag_model(build_script)
    try:
        run_id = run_case(config, run_script)
    except subprocess.CalledProcessError as exc:
        run_id = latest_run_id_for_prefix(config["structural_continuation"]["run_prefix"])
        record_operational_stop(
            run_id,
            args.variant,
            f"run_tpbm_dap.sh failed with exit code {exc.returncode}; see foamRun log for the last completed state",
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

    safeguard_direct = circulation_safeguard(reference_direct, challenger_direct)
    safeguard_long = circulation_safeguard(reference_long, challenger_long)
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
        "mgfc_continuation": config,
    }

    inject_metadata(run_id, config, comparison, prescreener)
    write_json(PROJECT_ROOT / "results" / "processed" / f"{run_id}_mgfc_config.json", config)
    write_json(PROJECT_ROOT / "results" / "summaries" / f"{run_id}_vs_{reference['run_id']}.json", comparison)
    print(run_id)


if __name__ == "__main__":
    main()
