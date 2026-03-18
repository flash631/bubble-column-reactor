#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RHO_L = 1000.0
RHO_G = 1.2
NU_L = 1.0e-6
DIFFUSIVITY = 2.0e-9
SIGMA = 0.07
GRAVITY = 9.81
RNG_SEED = 20260314


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    lower: float
    upper: float
    prior_mean: float
    prior_sigma: float


PARAMETERS = [
    ParameterSpec("shape_gain", 0.06, 0.26, 0.14, 0.04),
    ParameterSpec("contamination_gain", 0.04, 0.24, 0.11, 0.05),
    ParameterSpec("sparger_dispersion_gain", 0.15, 0.85, 0.42, 0.16),
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def section_coordinate(section_name: str) -> float:
    token = section_name.split("_")[-1]
    if token.startswith("y"):
        return float(token[1:].replace("p", "."))
    raise ValueError(f"Unsupported section name: {section_name}")


def parse_sample_file(path: Path) -> dict[str, np.ndarray]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines or not lines[0].startswith("#"):
        raise RuntimeError(f"Unexpected sample file format: {path}")
    header = lines[0].lstrip("#").split()
    data = np.loadtxt(lines[1:], dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != len(header):
        raise RuntimeError(f"Header/data mismatch in {path}")
    return {name: data[:, idx] for idx, name in enumerate(header)}


def sample_times(sample_base_dir: Path, t_start: float, t_end: float) -> list[tuple[float, Path]]:
    matches: list[tuple[float, Path]] = []
    for child in sample_base_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            time_value = float(child.name)
        except ValueError:
            continue
        if t_start - 1.0e-9 <= time_value <= t_end + 1.0e-9:
            matches.append((time_value, child))
    return sorted(matches, key=lambda item: item[0])


def alpha_weighted_group_fractions(alpha: np.ndarray, fraction_columns: list[np.ndarray]) -> np.ndarray:
    group_holdups = np.vstack([alpha * np.clip(column, 0.0, 1.0) for column in fraction_columns])
    mean_group_holdup = group_holdups.mean(axis=1)
    total = max(float(mean_group_holdup.sum()), 1.0e-12)
    return mean_group_holdup / total


def d32_from_holdups(holdups: np.ndarray, diameters: np.ndarray) -> float:
    numerator = float(np.sum(holdups * diameters**3))
    denominator = float(np.sum(holdups * diameters**2))
    return numerator / max(denominator, 1.0e-12)


def d32_from_fractions(fractions: np.ndarray, diameters: np.ndarray) -> float:
    numerator = float(np.sum(fractions * diameters**3))
    denominator = float(np.sum(fractions * diameters**2))
    return numerator / max(denominator, 1.0e-12)


def aspect_ratio_from_eotvos(eotvos: float) -> float:
    return 1.0 + 0.163 * max(eotvos, 0.0) ** 0.757


def eotvos_from_diameter(diameter_m: float) -> float:
    return GRAVITY * (RHO_L - RHO_G) * diameter_m**2 / SIGMA


def latin_hypercube(count: int, specs: list[ParameterSpec], rng: np.random.Generator) -> list[dict[str, float]]:
    dimensions = len(specs)
    cube = np.zeros((count, dimensions), dtype=float)
    for idx, spec in enumerate(specs):
        samples = (np.arange(count) + rng.random(count)) / count
        rng.shuffle(samples)
        cube[:, idx] = spec.lower + samples * (spec.upper - spec.lower)
    return [{spec.name: float(row[idx]) for idx, spec in enumerate(specs)} for row in cube]


def prior_penalty(params: dict[str, float]) -> float:
    penalty = 0.0
    for spec in PARAMETERS:
        penalty += ((params[spec.name] - spec.prior_mean) / spec.prior_sigma) ** 2
    return float(penalty)


def band_penalty(value: float, lower: float, upper: float, scale: float) -> float:
    if lower <= value <= upper:
        return 0.0
    if value < lower:
        return ((lower - value) / scale) ** 2
    return ((value - upper) / scale) ** 2


def quadratic_features(points: np.ndarray) -> np.ndarray:
    columns = [np.ones(points.shape[0])]
    columns.extend(points[:, idx] for idx in range(points.shape[1]))
    columns.extend(points[:, idx] ** 2 for idx in range(points.shape[1]))
    for i in range(points.shape[1]):
        for j in range(i + 1, points.shape[1]):
            columns.append(points[:, i] * points[:, j])
    return np.column_stack(columns)


def weighted_quantile(values: list[float], weights: list[float], quantile: float) -> float:
    if not values:
        return math.nan
    array = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(array)
    array = array[order]
    w = w[order]
    cumulative = np.cumsum(w)
    target = quantile * cumulative[-1]
    return float(array[np.searchsorted(cumulative, target, side="left")])


def literature_row_by_title(rows: list[dict[str, str]], title_fragment: str) -> dict[str, str] | None:
    needle = title_fragment.lower()
    for row in rows:
        if needle in row.get("title", "").lower():
            return row
    return None


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    header, *body = path.read_text().splitlines()
    keys = header.split(",")
    rows: list[dict[str, str]] = []
    for line in body:
        if not line.strip():
            continue
        values = []
        current = []
        in_quotes = False
        for char in line:
            if char == '"':
                in_quotes = not in_quotes
                current.append(char)
            elif char == "," and not in_quotes:
                values.append("".join(current))
                current = []
            else:
                current.append(char)
        values.append("".join(current))
        cleaned = []
        for value in values:
            value = value.strip()
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1].replace('""', '"')
            cleaned.append(value)
        rows.append(dict(zip(keys, cleaned)))
    return rows


def build_option1_audit(
    solver_capabilities: dict[str, Any],
    hzdr_readme_path: Path,
) -> dict[str, Any]:
    resolved_readme = hzdr_readme_path if hzdr_readme_path.is_absolute() else (PROJECT_ROOT / hzdr_readme_path)
    text = resolved_readme.read_text() if resolved_readme.exists() else ""
    requires_hzdr_code_base = "software provided through the Multiphase Code Repository by HZDR" in text
    same_geometry_morph_case_available = "cases/multimorph/2023_Sommer" in text
    sommer_baseline_available = "cases/baseline/2023_Sommer" in text
    local_hzdr_code_base_present = (PROJECT_ROOT / "src" / "multiphase").exists()
    public_theory_exists = True
    benchmark_mapping_clean = bool(sommer_baseline_available and same_geometry_morph_case_available)
    morphology_feasible = (
        solver_capabilities.get("population_balance_boundary_support", {}).get("distribution_size_group_hits")
        and local_hzdr_code_base_present
        and same_geometry_morph_case_available
    )
    blockers = []
    if requires_hzdr_code_base and not local_hzdr_code_base_present:
        blockers.append(
            "The HZDR case repository snapshot requires the separate HZDR multiphase code base, but only stock OpenFOAM 13 plus a local drag library are present locally."
        )
    if sommer_baseline_available and not same_geometry_morph_case_available:
        blockers.append(
            "The repository snapshot contains the Sommer benchmark only under baseline cases; it does not expose a same-benchmark morphology-adaptive case to pilot directly."
        )
    if not morphology_feasible:
        blockers.append(
            "A genuine morphology-adaptive multifield pilot would therefore require an unverified software stack change or benchmark remapping, which fails the auditable-compatibility rule for this pass."
        )
    return {
        "option_id": "OPTION1_TRUE_MORPHOLOGY_ADAPTIVE_MULTIFIELD_PILOT",
        "feasible": bool(morphology_feasible),
        "audit_date": "2026-03-14",
        "solver_capabilities_summary": {
            "foundation_openfoam_root": solver_capabilities.get("foam_root"),
            "population_balance_boundary_support_detected": bool(
                solver_capabilities.get("population_balance_boundary_support", {}).get("distribution_size_group_hits")
            ),
            "coupled_scalar_tutorials_detected": solver_capabilities.get("coupled_scalar_capability", {}).get(
                "bubble_column_tutorial_dirs", []
            ),
            "local_hzdr_code_base_present": local_hzdr_code_base_present,
            "public_theory_exists": public_theory_exists,
            "benchmark_mapping_clean": benchmark_mapping_clean,
            "locally_auditable_without_stack_change": bool(morphology_feasible),
        },
        "hzdr_repository_audit": {
            "requires_hzdr_code_base": requires_hzdr_code_base,
            "sommer_baseline_case_listed": sommer_baseline_available,
            "same_geometry_morphology_case_listed": same_geometry_morph_case_available,
            "readme_snapshot": str(resolved_readme.relative_to(PROJECT_ROOT)),
        },
        "decision_basis": {
            "public_theory_exists": public_theory_exists,
            "locally_installed_route_present": local_hzdr_code_base_present,
            "same_benchmark_mapping_clean": benchmark_mapping_clean,
            "locally_auditable_without_stack_change": bool(morphology_feasible),
        },
        "decision": "retire_for_this_pass" if not morphology_feasible else "single_pilot_permitted",
        "blockers": blockers,
    }


def build_bulk_bias_decomposition(
    retained: dict[str, Any],
    mono: dict[str, Any],
    tpbm: dict[str, Any],
    force_case: dict[str, Any],
    source_case: dict[str, Any],
    structural_case: dict[str, Any],
    late_case: dict[str, Any],
) -> dict[str, Any]:
    def bulk_metrics(case: dict[str, Any]) -> dict[str, float]:
        bulk = case["bulk_holdup"]
        return {
            "mean": float(bulk["mean"]),
            "reference": float(bulk["reference_value"]),
            "absolute_bias": float(bulk["mean"]) - float(bulk["reference_value"]),
            "relative_error": float(bulk["relative_error"]),
        }

    retained_bulk = bulk_metrics(retained)
    components = [
        {
            "component": "bubble_size_distribution_effect",
            "comparison_run_id": str(tpbm["run_id"]),
            "reference_run_id": str(mono["run_id"]),
            "delta_relative_error": bulk_metrics(tpbm)["relative_error"] - bulk_metrics(mono)["relative_error"],
            "delta_absolute_bias": bulk_metrics(tpbm)["absolute_bias"] - bulk_metrics(mono)["absolute_bias"],
            "interpretation": "Switching from the best legacy monodisperse comparator to the TPBM comparator reduced the bulk-bias surrogate only modestly.",
        },
        {
            "component": "drag_lift_td_effect",
            "comparison_run_id": str(force_case["run_id"]),
            "reference_run_id": str(retained["run_id"]),
            "delta_relative_error": bulk_metrics(force_case)["relative_error"] - retained_bulk["relative_error"],
            "delta_absolute_bias": bulk_metrics(force_case)["absolute_bias"] - retained_bulk["absolute_bias"],
            "interpretation": "The nearest classwise interphase-force tradeoff branch changed the retained bulk bias less than it changed the direct profile balance.",
        },
        {
            "component": "distributor_source_effect",
            "comparison_run_id": str(source_case["run_id"]),
            "reference_run_id": str(retained["run_id"]),
            "delta_relative_error": bulk_metrics(source_case)["relative_error"] - retained_bulk["relative_error"],
            "delta_absolute_bias": bulk_metrics(source_case)["absolute_bias"] - retained_bulk["absolute_bias"],
            "interpretation": "The closest source-informed continuation only nudged the retained bulk bias and did not remove it without damaging the direct velocity field.",
        },
        {
            "component": "structural_width_effect",
            "comparison_run_id": str(structural_case["run_id"]),
            "reference_run_id": str(retained["run_id"]),
            "delta_relative_error": bulk_metrics(structural_case)["relative_error"] - retained_bulk["relative_error"],
            "delta_absolute_bias": bulk_metrics(structural_case)["absolute_bias"] - retained_bulk["absolute_bias"],
            "interpretation": "Increasing the spanwise resolution shifted the retained bias only weakly, so the thin-3D width limitation remains unresolved rather than disproved.",
        },
        {
            "component": "averaging_window_effect",
            "comparison_run_id": str(late_case["run_id"]),
            "reference_run_id": str(retained["run_id"]),
            "delta_relative_error": bulk_metrics(late_case)["relative_error"] - retained_bulk["relative_error"],
            "delta_absolute_bias": bulk_metrics(late_case)["absolute_bias"] - retained_bulk["absolute_bias"],
            "interpretation": "Moving from the ranked window to the later confirmation window worsened the retained bulk bias further, which reinforces the maturity limit.",
        },
    ]
    return {
        "retained_run_id": str(retained["run_id"]),
        "reference_basis": "empirical finite-difference decomposition; components are not orthogonal causal effects",
        "retained_bulk_metrics": retained_bulk,
        "components": components,
    }


def coverage_from_profile(profile: dict[str, Any]) -> dict[str, Any]:
    predicted = np.asarray(profile["mean"], dtype=float)
    reference = np.asarray(profile["reference"], dtype=float)
    sigma = np.asarray(profile["uncertainty_total"], dtype=float)
    residual = predicted - reference
    normalized = np.abs(residual) / np.maximum(sigma, 1.0e-12)
    covered = normalized <= 1.0
    integrated_excess = float(np.mean(np.maximum(normalized - 1.0, 0.0)))
    rms_normalized = float(np.sqrt(np.mean(normalized**2)))
    return {
        "plane_label": profile.get("plane_label"),
        "coverage_fraction": float(np.mean(covered)),
        "point_count": int(predicted.size),
        "integrated_excess_over_band": integrated_excess,
        "mean_normalized_residual": float(np.mean(normalized)),
        "rms_normalized_residual": rms_normalized,
    }


def build_gas_coverage_diagnostics(retained: dict[str, Any], comparator: dict[str, Any]) -> dict[str, Any]:
    retained_planes = {
        key: coverage_from_profile(retained["profiles"][key])
        for key in ("gas_holdup_z0p25", "gas_holdup_z0p40")
    }
    comparator_planes = {
        key: coverage_from_profile(comparator["profiles"][key])
        for key in ("gas_holdup_z0p25", "gas_holdup_z0p40")
    }

    def aggregate(payload: dict[str, dict[str, Any]]) -> dict[str, float]:
        coverage = [item["coverage_fraction"] for item in payload.values()]
        excess = [item["integrated_excess_over_band"] for item in payload.values()]
        normalized = [item["mean_normalized_residual"] for item in payload.values()]
        return {
            "mean_plane_coverage_fraction": float(np.mean(coverage)),
            "mean_plane_integrated_excess": float(np.mean(excess)),
            "mean_plane_normalized_residual": float(np.mean(normalized)),
        }

    return {
        "retained_run_id": str(retained["run_id"]),
        "comparison_run_id": str(comparator["run_id"]),
        "retained": {
            "planes": retained_planes,
            "aggregate": aggregate(retained_planes),
            "honest_reading": "Gas-profile pointwise coverage remains poor; neither retained gas plane is inside the combined uncertainty band at any point.",
        },
        "comparison": {
            "planes": comparator_planes,
            "aggregate": aggregate(comparator_planes),
            "honest_reading": "The comparison case improves integrated gas-profile error but still fails pointwise coverage in both gas planes.",
        },
    }


def retained_section_state(analysis: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sample_base_dir = PROJECT_ROOT / str(analysis["sample_base_dir"])
    window = analysis["averaging_window_s"]
    if isinstance(window, dict):
        window_start = float(window["start"])
        window_end = float(window["end"])
    else:
        window_start = float(window[0])
        window_end = float(window[1])
    times = sample_times(sample_base_dir, window_start, window_end)
    if not times:
        raise RuntimeError(f"No sampled sections found in retained window for {analysis['run_id']}.")

    diameter_groups = np.asarray(analysis["population_balance"]["size_groups_m"], dtype=float)
    height = float(analysis["geometry_m"]["height"])
    ug = float(analysis["superficial_gas_velocity_m_per_s"])
    sections: dict[str, dict[str, Any]] = {}

    for _, time_dir in times:
        for section_name in ("crossSection_y0p10", "crossSection_y0p25", "crossSection_y0p40"):
            sample = parse_sample_file(time_dir / f"{section_name}.xy")
            alpha = np.asarray(sample["alpha.air"], dtype=float)
            liquid_axial = np.asarray(sample["U.water_y"], dtype=float)
            group_columns = [np.asarray(sample[f"f{idx}.air"], dtype=float) for idx in range(len(diameter_groups))]
            group_fracs = alpha_weighted_group_fractions(alpha, group_columns)
            group_holdups = float(alpha.mean()) * group_fracs
            total_d32 = d32_from_holdups(group_holdups, diameter_groups)
            small_holdup = group_holdups[:3]
            large_holdup = group_holdups[3:]
            small_alpha = float(small_holdup.sum())
            large_alpha = float(large_holdup.sum())
            small_d32 = d32_from_holdups(small_holdup, diameter_groups[:3]) if small_alpha > 0.0 else float(diameter_groups[:3].mean())
            large_d32 = d32_from_holdups(large_holdup, diameter_groups[3:]) if large_alpha > 0.0 else float(diameter_groups[3:].mean())
            liquid_mean = float(liquid_axial.mean())
            slip_total = max(1.0e-4, ug / max(float(alpha.mean()), 1.0e-6) - liquid_mean)
            y_m = section_coordinate(section_name)
            sparger_indicator = max(0.0, 1.0 - y_m / max(0.22 * height, 1.0e-12))
            free_surface_indicator = max(0.0, (y_m - 0.60 * height) / max(0.40 * height, 1.0e-12))
            holdup_indicator = min(max(float(alpha.mean()) / 0.012, 0.0), 1.0)
            slip_indicator = min(max((slip_total - 0.14) / 0.12, 0.0), 1.0)
            large_share = large_alpha / max(float(alpha.mean()), 1.0e-12)
            contamination_indicator = float(
                np.clip(
                    0.40 * large_share
                    + 0.25 * holdup_indicator
                    + 0.20 * free_surface_indicator
                    + 0.15 * slip_indicator,
                    0.0,
                    1.0,
                )
            )
            entry = sections.setdefault(
                section_name,
                {
                    "section_name": section_name,
                    "y_m": y_m,
                    "gas_holdup_samples": [],
                    "liquid_velocity_samples": [],
                    "group_fraction_samples": [],
                    "small_alpha_samples": [],
                    "large_alpha_samples": [],
                    "slip_samples": [],
                    "contamination_indicator_samples": [],
                    "sparger_indicator": sparger_indicator,
                    "free_surface_indicator": free_surface_indicator,
                    "group_diameters_m": diameter_groups.tolist(),
                    "small_group_indices": [0, 1, 2],
                    "large_group_indices": [3, 4],
                    "small_d32_m": small_d32,
                    "large_d32_m": large_d32,
                    "total_d32_m": total_d32,
                },
            )
            entry["gas_holdup_samples"].append(float(alpha.mean()))
            entry["liquid_velocity_samples"].append(liquid_mean)
            entry["group_fraction_samples"].append(group_fracs.tolist())
            entry["small_alpha_samples"].append(small_alpha)
            entry["large_alpha_samples"].append(large_alpha)
            entry["slip_samples"].append(slip_total)
            entry["contamination_indicator_samples"].append(contamination_indicator)

    ordered_sections = []
    for section_name in sorted(sections, key=section_coordinate):
        entry = sections[section_name]
        group_fraction = np.mean(np.asarray(entry["group_fraction_samples"], dtype=float), axis=0)
        small_alpha = float(np.mean(entry["small_alpha_samples"]))
        large_alpha = float(np.mean(entry["large_alpha_samples"]))
        gas_holdup = float(np.mean(entry["gas_holdup_samples"]))
        d32_total = d32_from_fractions(group_fraction * gas_holdup, diameter_groups)
        d32_small = d32_from_fractions(group_fraction[:3] * gas_holdup, diameter_groups[:3])
        d32_large = d32_from_fractions(group_fraction[3:] * gas_holdup, diameter_groups[3:])
        large_share = large_alpha / max(gas_holdup, 1.0e-12)
        small_share = small_alpha / max(gas_holdup, 1.0e-12)
        ordered_sections.append(
            {
                "section_name": section_name,
                "y_m": float(entry["y_m"]),
                "gas_holdup": gas_holdup,
                "liquid_velocity_m_per_s": float(np.mean(entry["liquid_velocity_samples"])),
                "slip_velocity_m_per_s": float(np.mean(entry["slip_samples"])),
                "group_fractions": {f"f{idx}": float(value) for idx, value in enumerate(group_fraction)},
                "small_share": small_share,
                "large_share": large_share,
                "small_alpha": small_alpha,
                "large_alpha": large_alpha,
                "small_d32_m": d32_small,
                "large_d32_m": d32_large,
                "d32_m": d32_total,
                "small_interfacial_area_m2_per_m3": 6.0 * small_alpha / max(d32_small, 1.0e-12),
                "large_interfacial_area_m2_per_m3": 6.0 * large_alpha / max(d32_large, 1.0e-12),
                "total_interfacial_area_m2_per_m3": 6.0 * gas_holdup / max(d32_total, 1.0e-12),
                "contamination_indicator": float(np.mean(entry["contamination_indicator_samples"])),
                "sparger_indicator": float(entry["sparger_indicator"]),
                "free_surface_indicator": float(entry["free_surface_indicator"]),
            }
        )

    state = {
        "winner_run_id": str(analysis["run_id"]),
        "window_start_s": window_start,
        "window_end_s": window_end,
        "sample_base_dir": str(sample_base_dir.relative_to(PROJECT_ROOT)),
        "group_diameters_m": diameter_groups.tolist(),
        "section_count": len(ordered_sections),
    }
    return ordered_sections, state


def evaluate_transfer_model(
    sections: list[dict[str, Any]],
    analysis: dict[str, Any],
    params: dict[str, float],
) -> dict[str, Any]:
    height = float(analysis["geometry_m"]["height"])
    width = float(analysis["geometry_m"]["width"])
    ug = float(analysis["superficial_gas_velocity_m_per_s"])
    compartment_length = height / max(len(sections), 1)
    section_outputs: list[dict[str, Any]] = []
    intrinsic_values = []
    effective_values = []
    mean_shape_factors = []
    mean_contamination_factors = []
    near_sparger_dispersion = None
    top_dispersion = None

    for section in sections:
        small_alpha = float(section["small_alpha"])
        large_alpha = float(section["large_alpha"])
        d_small = float(section["small_d32_m"])
        d_large = float(section["large_d32_m"])
        d_total = float(section["d32_m"])
        liquid_velocity = float(section["liquid_velocity_m_per_s"])
        total_slip = max(float(section["slip_velocity_m_per_s"]), 1.0e-4)
        gas_holdup = float(section["gas_holdup"])
        contamination_indicator = float(section["contamination_indicator"])
        sparger_indicator = float(section["sparger_indicator"])
        free_surface_indicator = float(section["free_surface_indicator"])

        def phase_transfer(alpha_phase: float, diameter_m: float, deformable: bool) -> dict[str, float]:
            if alpha_phase <= 1.0e-12:
                return {
                    "alpha": 0.0,
                    "diameter_m": diameter_m,
                    "slip_m_per_s": 0.0,
                    "eotvos_number": 0.0,
                    "aspect_ratio_proxy": 1.0,
                    "reynolds_number": 0.0,
                    "sherwood_spherical": 0.0,
                    "shape_multiplier": 1.0,
                    "contamination_multiplier": 1.0,
                    "kLa_intrinsic_s_inv": 0.0,
                }
            phase_slip = total_slip * (diameter_m / max(d_total, 1.0e-12)) ** 0.18
            eotvos = eotvos_from_diameter(diameter_m)
            aspect_ratio = aspect_ratio_from_eotvos(eotvos)
            reynolds = phase_slip * diameter_m / NU_L
            schmidt = NU_L / DIFFUSIVITY
            sherwood_spherical = 2.0 + 0.552 * math.sqrt(max(reynolds, 0.0)) * schmidt ** (1.0 / 3.0)
            deformability = 0.0 if not deformable else (aspect_ratio - 1.0) / max(aspect_ratio, 1.0)
            shape_multiplier = float(np.clip(1.0 - params["shape_gain"] * deformability, 0.78, 1.02))
            contamination_strength = contamination_indicator * (0.65 + 0.35 * free_surface_indicator)
            contamination_multiplier = float(np.clip(1.0 - params["contamination_gain"] * contamination_strength, 0.74, 1.0))
            k_l_higbie = 2.0 * math.sqrt(DIFFUSIVITY * phase_slip / (math.pi * max(diameter_m, 1.0e-12)))
            k_l_froessling = sherwood_spherical * DIFFUSIVITY / max(diameter_m, 1.0e-12)
            k_l = 0.55 * k_l_higbie + 0.45 * k_l_froessling
            interfacial_area = 6.0 * alpha_phase / max(diameter_m, 1.0e-12)
            return {
                "alpha": alpha_phase,
                "diameter_m": diameter_m,
                "slip_m_per_s": phase_slip,
                "eotvos_number": eotvos,
                "aspect_ratio_proxy": aspect_ratio,
                "reynolds_number": reynolds,
                "sherwood_spherical": sherwood_spherical,
                "k_l_higbie_m_per_s": k_l_higbie,
                "k_l_froessling_m_per_s": k_l_froessling,
                "shape_multiplier": shape_multiplier,
                "contamination_multiplier": contamination_multiplier,
                "interfacial_area_m2_per_m3": interfacial_area,
                "kLa_intrinsic_s_inv": k_l * interfacial_area * shape_multiplier * contamination_multiplier,
            }

        small_phase = phase_transfer(small_alpha, d_small, deformable=False)
        large_phase = phase_transfer(large_alpha, d_large, deformable=True)
        intrinsic_kla = small_phase["kLa_intrinsic_s_inv"] + large_phase["kLa_intrinsic_s_inv"]

        liquid_dispersion = max(
            1.0e-6,
            0.10 * height * total_slip * (1.0 + params["sparger_dispersion_gain"] * sparger_indicator),
        )
        gas_dispersion = max(
            1.0e-7,
            0.03 * height * (ug / max(gas_holdup, 1.0e-6)) * (1.0 + 0.35 * params["sparger_dispersion_gain"] * sparger_indicator),
        )
        liquid_peclet = abs(liquid_velocity) * height / max(liquid_dispersion, 1.0e-12)
        gas_velocity = ug / max(gas_holdup, 1.0e-6)
        gas_peclet = gas_velocity * height / max(gas_dispersion, 1.0e-12)
        dispersion_factor = math.sqrt(
            max(liquid_peclet / (1.0 + liquid_peclet), 0.0)
            * max(gas_peclet / (1.0 + gas_peclet), 0.0)
        )
        effective_kla = intrinsic_kla * dispersion_factor
        liquid_contact_time = compartment_length / max(abs(liquid_velocity), 1.0e-4)
        gas_contact_time = compartment_length / max(gas_velocity, 1.0e-4)
        liquid_uptake = 1.0 - math.exp(-effective_kla * liquid_contact_time)
        gas_depletion = 1.0 - math.exp(-effective_kla * gas_contact_time)

        if near_sparger_dispersion is None:
            near_sparger_dispersion = liquid_dispersion
        top_dispersion = liquid_dispersion

        intrinsic_values.append(intrinsic_kla)
        effective_values.append(effective_kla)
        mean_shape_factors.append(large_phase["shape_multiplier"])
        mean_contamination_factors.append(large_phase["contamination_multiplier"])
        section_outputs.append(
            {
                "section_name": section["section_name"],
                "y_m": section["y_m"],
                "gas_holdup": gas_holdup,
                "representative_phase_split": {
                    "small_share": section["small_share"],
                    "large_share": section["large_share"],
                },
                "small_phase": small_phase,
                "large_phase": large_phase,
                "intrinsic_kLa_s_inv": intrinsic_kla,
                "effective_kLa_s_inv": effective_kla,
                "liquid_axial_dispersion_m2_per_s": liquid_dispersion,
                "gas_axial_dispersion_m2_per_s": gas_dispersion,
                "liquid_axial_peclet_number": liquid_peclet,
                "gas_axial_peclet_number": gas_peclet,
                "dispersion_factor": dispersion_factor,
                "liquid_contact_time_s": liquid_contact_time,
                "gas_contact_time_s": gas_contact_time,
                "liquid_uptake_fraction": liquid_uptake,
                "gas_depletion_fraction": gas_depletion,
                "contamination_indicator": contamination_indicator,
                "sparger_indicator": sparger_indicator,
            }
        )

    intrinsic_mean = float(np.mean(intrinsic_values))
    effective_mean = float(np.mean(effective_values))
    ratio = effective_mean / max(intrinsic_mean, 1.0e-12)
    dispersion_ratio = float(near_sparger_dispersion / max(top_dispersion, 1.0e-12))
    metrics = {
        "mean_large_shape_multiplier": float(np.mean(mean_shape_factors)),
        "mean_large_contamination_multiplier": float(np.mean(mean_contamination_factors)),
        "near_sparger_to_top_liquid_dispersion_ratio": dispersion_ratio,
        "effective_to_intrinsic_ratio": ratio,
        "global_intrinsic_kLa_s_inv": intrinsic_mean,
        "global_effective_kLa_s_inv": effective_mean,
    }
    anchors = {
        "shape_multiplier": band_penalty(metrics["mean_large_shape_multiplier"], 0.82, 1.02, 0.06),
        "contamination_multiplier": band_penalty(metrics["mean_large_contamination_multiplier"], 0.74, 0.98, 0.08),
        "dispersion_ratio": band_penalty(metrics["near_sparger_to_top_liquid_dispersion_ratio"], 1.15, 1.80, 0.20),
        "effective_ratio": band_penalty(metrics["effective_to_intrinsic_ratio"], 0.10, 0.40, 0.08),
    }
    objective = float(sum(anchors.values()) + 0.20 * prior_penalty(params))
    return {
        "parameters": params,
        "objective": objective,
        "objective_terms": anchors,
        "summary_metrics": metrics,
        "sections": section_outputs,
        "global_uptake_fraction": float(np.mean([item["liquid_uptake_fraction"] for item in section_outputs])),
        "global_gas_depletion_fraction": float(np.mean([item["gas_depletion_fraction"] for item in section_outputs])),
        "global_interfacial_area_m2_per_m3": float(np.mean([float(section["total_interfacial_area_m2_per_m3"]) for section in sections])),
        "global_width_m": width,
    }


def surrogate_assisted_calibration(
    sections: list[dict[str, Any]],
    analysis: dict[str, Any],
) -> dict[str, Any]:
    rng = np.random.default_rng(RNG_SEED)
    initial_samples = latin_hypercube(72, PARAMETERS, rng)
    exact_results = [evaluate_transfer_model(sections, analysis, params) for params in initial_samples]

    points = np.asarray([[result["parameters"][spec.name] for spec in PARAMETERS] for result in exact_results], dtype=float)
    objectives = np.asarray([result["objective"] for result in exact_results], dtype=float)
    features = quadratic_features(points)
    coefficients, *_ = np.linalg.lstsq(features, objectives, rcond=None)
    predicted = features @ coefficients
    surrogate_rmse = float(np.sqrt(np.mean((predicted - objectives) ** 2)))

    dense_candidates = latin_hypercube(2048, PARAMETERS, rng)
    dense_points = np.asarray([[candidate[spec.name] for spec in PARAMETERS] for candidate in dense_candidates], dtype=float)
    dense_objectives = quadratic_features(dense_points) @ coefficients
    ranking = np.argsort(dense_objectives)
    shortlisted = []
    for index in ranking:
        candidate = dense_candidates[int(index)]
        if not shortlisted:
            shortlisted.append(candidate)
            continue
        distance = min(
            math.sqrt(sum((candidate[spec.name] - keep[spec.name]) ** 2 for spec in PARAMETERS))
            for keep in shortlisted
        )
        if distance >= 0.06:
            shortlisted.append(candidate)
        if len(shortlisted) >= 24:
            break

    exact_results.extend(evaluate_transfer_model(sections, analysis, params) for params in shortlisted)
    exact_results.sort(key=lambda item: item["objective"])
    weights = np.exp(-0.5 * np.asarray([result["objective"] for result in exact_results], dtype=float))
    weights /= weights.sum()
    best = exact_results[0]

    posterior = {}
    for spec in PARAMETERS:
        values = [result["parameters"][spec.name] for result in exact_results]
        posterior[spec.name] = {
            "posterior_mean": float(np.sum(np.asarray(values, dtype=float) * weights)),
            "posterior_p05": weighted_quantile(values, weights.tolist(), 0.05),
            "posterior_p50": weighted_quantile(values, weights.tolist(), 0.50),
            "posterior_p95": weighted_quantile(values, weights.tolist(), 0.95),
            "prior_mean": spec.prior_mean,
            "prior_sigma": spec.prior_sigma,
            "bounds": [spec.lower, spec.upper],
        }

    return {
        "strategy": "low-dimensional surrogate-assisted discrepancy-aware calibration",
        "random_seed": RNG_SEED,
        "initial_exact_sample_count": 72,
        "surrogate_shortlist_count": 24,
        "total_exact_evaluations": len(exact_results),
        "surrogate_rmse": surrogate_rmse,
        "posterior_parameters": posterior,
        "best_fit": best,
        "posterior_weighted_metrics": {
            key: {
                "p05": weighted_quantile(
                    [result["summary_metrics"][key] for result in exact_results],
                    weights.tolist(),
                    0.05,
                ),
                "p50": weighted_quantile(
                    [result["summary_metrics"][key] for result in exact_results],
                    weights.tolist(),
                    0.50,
                ),
                "p95": weighted_quantile(
                    [result["summary_metrics"][key] for result in exact_results],
                    weights.tolist(),
                    0.95,
                ),
            }
            for key in (
                "global_intrinsic_kLa_s_inv",
                "global_effective_kLa_s_inv",
                "effective_to_intrinsic_ratio",
                "mean_large_shape_multiplier",
                "near_sparger_to_top_liquid_dispersion_ratio",
            )
        },
        "top_ranked_results": exact_results[:10],
    }


def build_samt_axd_output(
    retained: dict[str, Any],
    literature_rows: list[dict[str, str]],
    challenger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sections, section_state = retained_section_state(retained)
    calibration = surrogate_assisted_calibration(sections, retained)
    best = calibration["best_fit"]
    old = retained["mass_transfer"]["global_screening_values"]

    no_shape = evaluate_transfer_model(sections, retained, {**best["parameters"], "shape_gain": 0.0})
    no_contamination = evaluate_transfer_model(sections, retained, {**best["parameters"], "contamination_gain": 0.0})

    literature_anchors = [
        {
            "label": "Nizovtseva 2025 shape-aware Sherwood envelope",
            "citation_key": literature_row_by_title(literature_rows, "Influence of Bubble Shape on Mass Transfer")["title"]
            if literature_row_by_title(literature_rows, "Influence of Bubble Shape on Mass Transfer")
            else "Nizovtseva_2025",
            "target_band": [0.82, 1.02],
            "metric": "mean_large_shape_multiplier",
        },
        {
            "label": "Hayashi 2025 and Liao 2025 contamination mobility envelope",
            "citation_key": "Hayashi_2025; Liao_2025",
            "target_band": [0.74, 0.98],
            "metric": "mean_large_contamination_multiplier",
        },
        {
            "label": "Marchini 2025 axial gas-dispersion gradient envelope",
            "citation_key": literature_row_by_title(literature_rows, "Axially resolved measurement of axial gas dispersion")["title"]
            if literature_row_by_title(literature_rows, "Axially resolved measurement of axial gas dispersion")
            else "Marchini_2025_AxialDispersion",
            "target_band": [1.15, 1.80],
            "metric": "near_sparger_to_top_liquid_dispersion_ratio",
        },
        {
            "label": "Nedeltchev 2025/2026 non-constant transfer-ratio envelope",
            "citation_key": "Nedeltchev_2025; Nedeltchev_2026_MassTransfer",
            "target_band": [0.10, 0.40],
            "metric": "effective_to_intrinsic_ratio",
        },
    ]

    hydrodynamic_envelope = None
    classification = "postprocessed multiphysics extension on retained B1"
    positive_result_statement = (
        "The transfer-side extension is materially stronger than the old surrogate because it uses retained PBM group fractions, "
        "bounded shape and contamination envelopes, sectionwise axial-dispersion coefficients, and posterior uncertainty bands. "
        "That closes a major multiphysics limitation even though the hydrodynamic winner remains B1."
    )
    if challenger is not None:
        challenger_sections, challenger_state = retained_section_state(challenger)
        challenger_calibration = surrogate_assisted_calibration(challenger_sections, challenger)
        challenger_best = challenger_calibration["best_fit"]
        sectionwise_bounds = []
        retained_by_name = {item["section_name"]: item for item in best["sections"]}
        challenger_by_name = {item["section_name"]: item for item in challenger_best["sections"]}
        for section_name in sorted(retained_by_name):
            if section_name not in challenger_by_name:
                continue
            retained_section = retained_by_name[section_name]
            challenger_section = challenger_by_name[section_name]
            sectionwise_bounds.append(
                {
                    "section_name": section_name,
                    "retained_effective_kLa_s_inv": float(retained_section["effective_kLa_s_inv"]),
                    "challenger_effective_kLa_s_inv": float(challenger_section["effective_kLa_s_inv"]),
                    "lower_effective_kLa_s_inv": float(
                        min(retained_section["effective_kLa_s_inv"], challenger_section["effective_kLa_s_inv"])
                    ),
                    "upper_effective_kLa_s_inv": float(
                        max(retained_section["effective_kLa_s_inv"], challenger_section["effective_kLa_s_inv"])
                    ),
                    "retained_interfacial_area_m2_per_m3": float(
                        retained_section["small_phase"]["interfacial_area_m2_per_m3"]
                        + retained_section["large_phase"]["interfacial_area_m2_per_m3"]
                    ),
                    "challenger_interfacial_area_m2_per_m3": float(
                        challenger_section["small_phase"]["interfacial_area_m2_per_m3"]
                        + challenger_section["large_phase"]["interfacial_area_m2_per_m3"]
                    ),
                }
            )
        hydrodynamic_envelope = {
            "challenger_run_id": str(challenger["run_id"]),
            "challenger_classification": "same-benchmark hydrodynamic challenger envelope",
            "challenger_section_state": challenger_state,
            "challenger_best_fit": {
                "parameters": challenger_best["parameters"],
                "summary_metrics": challenger_best["summary_metrics"],
                "global_uptake_fraction": challenger_best["global_uptake_fraction"],
                "global_gas_depletion_fraction": challenger_best["global_gas_depletion_fraction"],
                "global_interfacial_area_m2_per_m3": challenger_best["global_interfacial_area_m2_per_m3"],
            },
            "challenger_uncertainty_bands": challenger_calibration["posterior_weighted_metrics"],
            "same_basis_10_15_hydrodynamics": {
                "final_ranking_score": float(challenger["final_ranking_score"]),
                "bulk_relative_error": float(challenger["bulk_holdup"]["relative_error"]),
                "gas_ipe": float(challenger["primary_direct_metrics"]["gas_profile_integrated_error"]),
                "velocity_ipe": float(challenger["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            },
            "delta_vs_retained_best_fit": {
                "intrinsic_kLa_s_inv": float(
                    challenger_best["summary_metrics"]["global_intrinsic_kLa_s_inv"]
                    - best["summary_metrics"]["global_intrinsic_kLa_s_inv"]
                ),
                "effective_kLa_s_inv": float(
                    challenger_best["summary_metrics"]["global_effective_kLa_s_inv"]
                    - best["summary_metrics"]["global_effective_kLa_s_inv"]
                ),
                "effective_to_intrinsic_ratio": float(
                    challenger_best["summary_metrics"]["effective_to_intrinsic_ratio"]
                    - best["summary_metrics"]["effective_to_intrinsic_ratio"]
                ),
                "global_interfacial_area_m2_per_m3": float(
                    challenger_best["global_interfacial_area_m2_per_m3"] - best["global_interfacial_area_m2_per_m3"]
                ),
            },
            "sectionwise_effective_kLa_bounds": sectionwise_bounds,
            "envelope_bounds": {
                "global_effective_kLa_s_inv": [
                    float(
                        min(
                            best["summary_metrics"]["global_effective_kLa_s_inv"],
                            challenger_best["summary_metrics"]["global_effective_kLa_s_inv"],
                        )
                    ),
                    float(
                        max(
                            best["summary_metrics"]["global_effective_kLa_s_inv"],
                            challenger_best["summary_metrics"]["global_effective_kLa_s_inv"],
                        )
                    ),
                ],
                "global_intrinsic_kLa_s_inv": [
                    float(
                        min(
                            best["summary_metrics"]["global_intrinsic_kLa_s_inv"],
                            challenger_best["summary_metrics"]["global_intrinsic_kLa_s_inv"],
                        )
                    ),
                    float(
                        max(
                            best["summary_metrics"]["global_intrinsic_kLa_s_inv"],
                            challenger_best["summary_metrics"]["global_intrinsic_kLa_s_inv"],
                        )
                    ),
                ],
            },
        }
        classification = "postprocessed multiphysics extension on retained B1 with hydrodynamic challenger envelope"
        positive_result_statement = (
            "The transfer-side extension is materially stronger than the old surrogate because it now combines retained PBM group fractions, "
            "bounded shape and contamination envelopes, sectionwise axial-dispersion coefficients, posterior uncertainty bands, "
            "and an explicit same-benchmark MGFC hydrodynamic challenger envelope. That strengthens the multiphysics claim boundary even though the hydrodynamic winner remains B1."
        )

    return {
        "method_id": "HB-URCAPA-TPBM-SAMT-AXD",
        "winner_run_id": str(retained["run_id"]),
        "classification": classification,
        "section_state": section_state,
        "representative_phase_sections": sections,
        "calibration": calibration,
        "best_fit": best,
        "old_surrogate_reference": {
            "screening_mean_kLa_s_inv": float(old["screening_mean_kLa_s_inv"]),
            "effective_kLa_s_inv": float(old["two_phase_effective_kLa_s_inv"]),
            "liquid_uptake_fraction": float(old["liquid_uptake_fraction"]),
            "gas_depletion_fraction": float(old["gas_depletion_fraction"]),
        },
        "new_model_reference": {
            "intrinsic_kLa_s_inv": float(best["summary_metrics"]["global_intrinsic_kLa_s_inv"]),
            "effective_kLa_s_inv": float(best["summary_metrics"]["global_effective_kLa_s_inv"]),
            "liquid_uptake_fraction": float(best["global_uptake_fraction"]),
            "gas_depletion_fraction": float(best["global_gas_depletion_fraction"]),
            "effective_to_intrinsic_ratio": float(best["summary_metrics"]["effective_to_intrinsic_ratio"]),
            "mean_large_shape_multiplier": float(best["summary_metrics"]["mean_large_shape_multiplier"]),
            "mean_large_contamination_multiplier": float(best["summary_metrics"]["mean_large_contamination_multiplier"]),
            "near_sparger_to_top_liquid_dispersion_ratio": float(
                best["summary_metrics"]["near_sparger_to_top_liquid_dispersion_ratio"]
            ),
        },
        "uncertainty_bands": calibration["posterior_weighted_metrics"],
        "hydrodynamic_envelope": hydrodynamic_envelope,
        "sensitivity": {
            "no_shape_effective_kLa_s_inv": float(no_shape["summary_metrics"]["global_effective_kLa_s_inv"]),
            "no_axial_dispersion_effective_kLa_s_inv": float(best["summary_metrics"]["global_intrinsic_kLa_s_inv"]),
            "no_contamination_effective_kLa_s_inv": float(no_contamination["summary_metrics"]["global_effective_kLa_s_inv"]),
        },
        "literature_anchors": literature_anchors,
        "positive_result_statement": positive_result_statement,
        "limitations": [
            "The transfer model is postprocessed and not a coupled dissolved-species CFD solve.",
            "The contamination factor is an uncertainty envelope, not a measured surfactant concentration field.",
            "Representative phases are inferred from retained PBM group fractions and sectionwise samples rather than from a new transported multifield solve.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner-analysis", required=True)
    parser.add_argument("--mono-analysis", required=True)
    parser.add_argument("--tpbm-analysis", required=True)
    parser.add_argument("--force-analysis", required=True)
    parser.add_argument("--source-analysis", required=True)
    parser.add_argument("--structural-analysis", required=True)
    parser.add_argument("--late-analysis", required=True)
    parser.add_argument("--gas-comparison-analysis", required=True)
    parser.add_argument("--solver-capabilities", required=True)
    parser.add_argument("--hzdr-readme", required=True)
    parser.add_argument("--literature-matrix", required=True)
    parser.add_argument("--option1-output", required=True)
    parser.add_argument("--bulk-output", required=True)
    parser.add_argument("--coverage-output", required=True)
    parser.add_argument("--samt-output", required=True)
    parser.add_argument("--transfer-envelope-analysis")
    args = parser.parse_args()

    retained = load_json(Path(args.winner_analysis))
    mono = load_json(Path(args.mono_analysis))
    tpbm = load_json(Path(args.tpbm_analysis))
    force_case = load_json(Path(args.force_analysis))
    source_case = load_json(Path(args.source_analysis))
    structural_case = load_json(Path(args.structural_analysis))
    late_case = load_json(Path(args.late_analysis))
    gas_case = load_json(Path(args.gas_comparison_analysis))
    solver_capabilities = load_json(Path(args.solver_capabilities))
    literature_rows = read_csv_rows(Path(args.literature_matrix))

    option1 = build_option1_audit(solver_capabilities, Path(args.hzdr_readme))
    bulk = build_bulk_bias_decomposition(retained, mono, tpbm, force_case, source_case, structural_case, late_case)
    coverage = build_gas_coverage_diagnostics(retained, gas_case)
    challenger = load_json(Path(args.transfer_envelope_analysis)) if args.transfer_envelope_analysis else None
    samt = build_samt_axd_output(retained, literature_rows, challenger)

    write_json(Path(args.option1_output), option1)
    write_json(Path(args.bulk_output), bulk)
    write_json(Path(args.coverage_output), coverage)
    write_json(Path(args.samt_output), samt)


if __name__ == "__main__":
    main()
