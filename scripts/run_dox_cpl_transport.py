#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.sparse.linalg import spsolve


ROOT = Path(__file__).resolve().parents[1]
OXYGEN_DIFFUSIVITY = 2.05e-9
WATER_KINEMATIC_VISCOSITY = 1.0e-6
OXYGEN_SATURATION_MOL_PER_M3 = 0.258
GAS_INLET_O2_FRACTION = 0.2095
GAS_TOTAL_MOLAR_CONCENTRATION = 40.9
RNG_SEED = 20260315
GROUP_DIAMETERS = np.array([0.0023, 0.0028, 0.0033, 0.0039, 0.0046], dtype=float)
SECTION_SPLITS = (0.0, 0.17, 0.33, 0.50)
HISTORY_TIMES = np.array([0.0, 15.0, 30.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=float)


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    lower: float
    upper: float
    prior_mean: float
    prior_sigma: float


PARAMETERS = (
    ParameterSpec("liquid_diffusivity_gain", 0.90, 1.15, 1.0, 0.06),
    ParameterSpec("liquid_axial_dispersion_gain", 0.75, 1.20, 0.95, 0.14),
    ParameterSpec("gas_axial_dispersion_gain", 0.80, 1.25, 1.0, 0.15),
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def re_search(pattern: str, text: str, dotall: bool = False):
    flags = re.S if dotall else 0
    return re.search(pattern, text, flags)


def parse_internal_scalar(text: str) -> np.ndarray:
    match = re_search(r"internalField\s+nonuniform List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", text, dotall=True)
    if match is None:
        raise RuntimeError("Unable to parse scalar internalField.")
    count = int(match.group(1))
    values = [float(token) for token in match.group(2).split()]
    if len(values) != count:
        raise RuntimeError(f"Expected {count} scalar values, found {len(values)}.")
    return np.asarray(values, dtype=float)


def parse_internal_vector(text: str) -> np.ndarray:
    match = re_search(r"internalField\s+nonuniform List<vector>\s+(\d+)\s*\((.*?)\)\s*;", text, dotall=True)
    if match is None:
        raise RuntimeError("Unable to parse vector internalField.")
    count = int(match.group(1))
    tuples = re.findall(r"\(([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\)", match.group(2))
    if len(tuples) != count:
        raise RuntimeError(f"Expected {count} vectors, found {len(tuples)}.")
    return np.asarray([[float(a), float(b), float(c)] for a, b, c in tuples], dtype=float)


def parse_field_file(path: Path) -> np.ndarray:
    text = path.read_text()
    if "List<vector>" in text:
        return parse_internal_vector(text)
    if "List<scalar>" in text:
        return parse_internal_scalar(text)
    raise RuntimeError(f"Unsupported field format in {path}.")


def case_times(case_dir: Path, window: tuple[float, float]) -> list[Path]:
    start, end = window
    times = []
    for child in case_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            time_value = float(child.name)
        except ValueError:
            continue
        if start <= time_value <= end:
            times.append((time_value, child))
    return [item[1] for item in sorted(times)]


def weighted_moment_from_holdups(holdups: np.ndarray, diameters: np.ndarray, p: int, q: int) -> float:
    numerator = np.sum(holdups * diameters**p)
    denominator = np.sum(holdups * diameters**q)
    if denominator <= 1.0e-16:
        return float(np.mean(diameters))
    return float(numerator / denominator)


def d32_from_holdups(holdups: np.ndarray, diameters: np.ndarray) -> float:
    return weighted_moment_from_holdups(holdups, diameters, 3, 2)


def d43_from_holdups(holdups: np.ndarray, diameters: np.ndarray) -> float:
    return weighted_moment_from_holdups(holdups, diameters, 4, 3)


def d20_from_holdups(holdups: np.ndarray, diameters: np.ndarray) -> float:
    return weighted_moment_from_holdups(holdups, diameters, 2, 1)


def latin_hypercube(count: int, specs: tuple[ParameterSpec, ...], rng: np.random.Generator) -> list[dict[str, float]]:
    base = np.zeros((count, len(specs)), dtype=float)
    for idx, spec in enumerate(specs):
        bins = (np.arange(count, dtype=float) + rng.random(count)) / count
        rng.shuffle(bins)
        base[:, idx] = spec.lower + bins * (spec.upper - spec.lower)
    return [{spec.name: float(base[row, col]) for col, spec in enumerate(specs)} for row in range(count)]


def quadratic_features(points: np.ndarray) -> np.ndarray:
    columns = [np.ones(len(points), dtype=float)]
    for idx in range(points.shape[1]):
        columns.append(points[:, idx])
    for idx in range(points.shape[1]):
        columns.append(points[:, idx] ** 2)
    for i in range(points.shape[1]):
        for j in range(i + 1, points.shape[1]):
            columns.append(points[:, i] * points[:, j])
    return np.column_stack(columns)


def weighted_quantile(values: list[float], weights: list[float], quantile: float) -> float:
    array = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(array)
    array = array[order]
    w = w[order]
    cumulative = np.cumsum(w)
    if cumulative[-1] <= 0.0:
        return float(array[len(array) // 2])
    target = quantile * cumulative[-1]
    return float(array[np.searchsorted(cumulative, target, side="left")])


def band_penalty(value: float, lower: float, upper: float, scale: float) -> float:
    if lower <= value <= upper:
        return 0.0
    if value < lower:
        return ((lower - value) / max(scale, 1.0e-12)) ** 2
    return ((value - upper) / max(scale, 1.0e-12)) ** 2


def infer_grid(analysis: dict[str, Any]) -> dict[str, Any]:
    nx, ny, nz = [int(item) for item in analysis["mesh_cells"]]
    width = float(analysis["geometry_m"]["width"])
    height = float(analysis["geometry_m"]["height"])
    depth = float(analysis["geometry_m"]["depth"])
    dx = width / nx
    dy = height / ny
    dz = depth / nz
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    z = (np.arange(nz) + 0.5) * dz
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "x": xx,
        "y": yy,
        "z": zz,
        "cell_volume": dx * dy * dz,
    }


def load_time_averaged_fields(analysis: dict[str, Any]) -> dict[str, np.ndarray]:
    case_dir = ROOT / str(analysis["case_dir"])
    window = analysis["averaging_window_s"]
    time_dirs = case_times(case_dir, (float(window[0]), float(window[1])))
    if not time_dirs:
        raise RuntimeError(f"No case times found inside averaging window for {analysis['run_id']}.")

    vector_names = ("U.air", "U.water")
    scalar_names = ("alpha.air", "alpha.water", "f0.air", "f1.air", "f2.air", "f3.air", "f4.air")
    accumulators: dict[str, np.ndarray] = {}
    for time_dir in time_dirs:
        for name in vector_names + scalar_names:
            data = parse_field_file(time_dir / name)
            accumulators[name] = accumulators.get(name, np.zeros_like(data, dtype=float)) + data
    count = float(len(time_dirs))
    return {name: values / count for name, values in accumulators.items()}


def reshape_field(data: np.ndarray, grid: dict[str, Any]) -> np.ndarray:
    array = np.asarray(data, dtype=float)
    cell_count = grid["nx"] * grid["ny"] * grid["nz"]
    if array.ndim == 1:
        return array.reshape((grid["nx"], grid["ny"], grid["nz"]), order="C")
    if array.ndim == 2 and array.shape[0] == cell_count:
        return array.reshape((grid["nx"], grid["ny"], grid["nz"], array.shape[1]), order="C")
    raise RuntimeError(f"Unexpected field shape {array.shape} for grid with {cell_count} cells.")


def build_hydrodynamic_state(analysis: dict[str, Any], samt_payload: dict[str, Any]) -> dict[str, Any]:
    grid = infer_grid(analysis)
    averaged = load_time_averaged_fields(analysis)
    alpha_g = reshape_field(averaged["alpha.air"], grid)
    alpha_l = reshape_field(averaged["alpha.water"], grid)
    u_air = reshape_field(averaged["U.air"], grid)
    u_water = reshape_field(averaged["U.water"], grid)
    group_fields = np.stack([reshape_field(averaged[f"f{idx}.air"], grid) for idx in range(5)], axis=0)
    group_fields = np.clip(group_fields, 0.0, None)
    field_sum = np.maximum(np.sum(group_fields, axis=0), 1.0e-12)
    group_fractions = group_fields / field_sum
    group_holdups = group_fractions * alpha_g

    d32_total = np.zeros_like(alpha_g)
    d43_total = np.zeros_like(alpha_g)
    d20_total = np.zeros_like(alpha_g)
    d32_small = np.zeros_like(alpha_g)
    d32_large = np.zeros_like(alpha_g)
    small_alpha = np.sum(group_holdups[:3], axis=0)
    large_alpha = np.sum(group_holdups[3:], axis=0)
    flat_total = group_holdups.reshape((5, -1))
    flat_small = group_holdups[:3].reshape((3, -1))
    flat_large = group_holdups[3:].reshape((2, -1))
    d32_total.flat[:] = [d32_from_holdups(flat_total[:, idx], GROUP_DIAMETERS) for idx in range(flat_total.shape[1])]
    d43_total.flat[:] = [d43_from_holdups(flat_total[:, idx], GROUP_DIAMETERS) for idx in range(flat_total.shape[1])]
    d20_total.flat[:] = [d20_from_holdups(flat_total[:, idx], GROUP_DIAMETERS) for idx in range(flat_total.shape[1])]
    d32_small.flat[:] = [d32_from_holdups(flat_small[:, idx], GROUP_DIAMETERS[:3]) for idx in range(flat_small.shape[1])]
    d32_large.flat[:] = [d32_from_holdups(flat_large[:, idx], GROUP_DIAMETERS[3:]) for idx in range(flat_large.shape[1])]

    slip = np.linalg.norm(u_air - u_water, axis=-1)
    large_share = large_alpha / np.maximum(alpha_g, 1.0e-12)
    holdup_indicator = np.clip(alpha_g / 0.012, 0.0, 1.0)
    slip_indicator = np.clip((slip - 0.14) / 0.12, 0.0, 1.0)
    y = grid["y"]
    height = float(analysis["geometry_m"]["height"])
    sparger_indicator = np.maximum(0.0, 1.0 - y / max(0.22 * height, 1.0e-12))
    free_surface_indicator = np.maximum(0.0, (y - 0.60 * height) / max(0.40 * height, 1.0e-12))
    contamination_indicator = np.clip(
        0.40 * large_share + 0.25 * holdup_indicator + 0.20 * free_surface_indicator + 0.15 * slip_indicator,
        0.0,
        1.0,
    )

    best = samt_payload["best_fit"]["parameters"]
    shape_gain = float(best["shape_gain"])
    contamination_gain = float(best["contamination_gain"])
    inherited_dispersion_gain = float(best["sparger_dispersion_gain"])

    eotvos_small = 1000.0 * 9.81 * d32_small**2 / 0.07
    eotvos_large = 1000.0 * 9.81 * d32_large**2 / 0.07
    aspect_small = 1.0 + 0.20 * np.tanh(np.maximum(eotvos_small - 1.0, 0.0) / 2.5)
    aspect_large = 1.0 + 0.20 * np.tanh(np.maximum(eotvos_large - 1.0, 0.0) / 2.5)
    deformability_small = (aspect_small - 1.0) / np.maximum(aspect_small, 1.0)
    deformability_large = (aspect_large - 1.0) / np.maximum(aspect_large, 1.0)
    shape_multiplier_small = np.clip(1.0 + 0.12 * shape_gain * deformability_small, 0.94, 1.05)
    shape_multiplier_large = np.clip(1.0 + 0.35 * shape_gain * deformability_large, 0.88, 1.16)
    contamination_strength = contamination_indicator * (0.65 + 0.35 * free_surface_indicator)
    contamination_multiplier = np.clip(1.0 - contamination_gain * contamination_strength, 0.74, 1.0)

    return {
        "grid": grid,
        "alpha_g": alpha_g,
        "alpha_l": alpha_l,
        "u_air": u_air,
        "u_water": u_water,
        "slip": slip,
        "small_alpha": small_alpha,
        "large_alpha": large_alpha,
        "d20_total": d20_total,
        "d32_total": d32_total,
        "d43_total": d43_total,
        "d32_small": d32_small,
        "d32_large": d32_large,
        "contamination_indicator": contamination_indicator,
        "sparger_indicator": sparger_indicator,
        "free_surface_indicator": free_surface_indicator,
        "shape_multiplier_small": shape_multiplier_small,
        "shape_multiplier_large": shape_multiplier_large,
        "contamination_multiplier": contamination_multiplier,
        "inherited_dispersion_gain": inherited_dispersion_gain,
        "group_fractions": group_fractions,
    }


def section_masks(grid: dict[str, Any]) -> list[np.ndarray]:
    y = grid["y"]
    masks = []
    for lower, upper in zip(SECTION_SPLITS[:-1], SECTION_SPLITS[1:]):
        mask = (y >= lower) & (y < upper if upper < SECTION_SPLITS[-1] else y <= upper + 1.0e-12)
        masks.append(mask)
    return masks


def local_transfer_fields(state: dict[str, Any], params: dict[str, float], analysis: dict[str, Any]) -> dict[str, np.ndarray]:
    diffusivity = OXYGEN_DIFFUSIVITY * params["liquid_diffusivity_gain"]
    total_slip = np.maximum(state["slip"], 1.0e-4)
    d_total = np.maximum(state["d32_total"], 1.0e-12)
    d_small = np.maximum(state["d32_small"], 1.0e-12)
    d_large = np.maximum(state["d32_large"], 1.0e-12)

    phase_slip_small = total_slip * (d_small / d_total) ** 0.15
    phase_slip_large = total_slip * (d_large / d_total) ** 0.15
    reynolds_small = phase_slip_small * d_small / WATER_KINEMATIC_VISCOSITY
    reynolds_large = phase_slip_large * d_large / WATER_KINEMATIC_VISCOSITY
    schmidt = WATER_KINEMATIC_VISCOSITY / diffusivity
    sherwood_small = 2.0 + 0.60 * np.sqrt(np.maximum(reynolds_small, 0.0)) * schmidt ** (1.0 / 3.0)
    sherwood_large = 2.0 + 0.60 * np.sqrt(np.maximum(reynolds_large, 0.0)) * schmidt ** (1.0 / 3.0)

    k_l_clean_small = sherwood_small * diffusivity / d_small
    k_l_clean_large = sherwood_large * diffusivity / d_large
    k_l_small = k_l_clean_small * state["shape_multiplier_small"] * state["contamination_multiplier"]
    k_l_large = k_l_clean_large * state["shape_multiplier_large"] * state["contamination_multiplier"]

    a_small = 6.0 * state["small_alpha"] / d_small
    a_large = 6.0 * state["large_alpha"] / d_large
    interfacial_area = np.maximum(a_small + a_large, 1.0e-10)
    intrinsic_kla = k_l_small * a_small + k_l_large * a_large

    height = float(analysis["geometry_m"]["height"])
    ug = float(analysis["superficial_gas_velocity_m_per_s"])
    liquid_dispersion = np.maximum(
        1.0e-6,
        params["liquid_axial_dispersion_gain"]
        * 0.09
        * height
        * total_slip
        * (1.0 + state["inherited_dispersion_gain"] * state["sparger_indicator"]),
    )
    gas_dispersion = np.maximum(
        1.0e-7,
        params["gas_axial_dispersion_gain"]
        * 0.035
        * height
        * (ug / np.maximum(state["alpha_g"], 8.0e-5))
        * (1.0 + 0.30 * state["inherited_dispersion_gain"] * state["sparger_indicator"]),
    )

    liquid_velocity_y = state["u_water"][..., 1]
    gas_velocity_y = state["u_air"][..., 1]
    pe_l = np.abs(liquid_velocity_y) * height / np.maximum(liquid_dispersion, 1.0e-9)
    pe_g = np.abs(gas_velocity_y) * height / np.maximum(gas_dispersion, 1.0e-9)
    shape_factor = (k_l_small * a_small + k_l_large * a_large) / np.maximum(
        k_l_clean_small * a_small + k_l_clean_large * a_large,
        1.0e-12,
    )
    return {
        "diffusivity_m2_per_s": np.full_like(intrinsic_kla, diffusivity),
        "local_intrinsic_kLa_s_inv": intrinsic_kla,
        "liquid_axial_dispersion_m2_per_s": liquid_dispersion,
        "gas_axial_dispersion_m2_per_s": gas_dispersion,
        "interfacial_area_m2_per_m3": interfacial_area,
        "local_Sh": (sherwood_small * a_small + sherwood_large * a_large) / np.maximum(interfacial_area, 1.0e-12),
        "local_Pe_l": pe_l,
        "local_Pe_g": pe_g,
        "shape_factor": shape_factor,
        "contamination_factor": state["contamination_multiplier"],
    }


def fit_global_kla(times: np.ndarray, concentrations: np.ndarray, c_star: float) -> float:
    def model(time_value: np.ndarray, kla: float) -> np.ndarray:
        return c_star * (1.0 - np.exp(-kla * time_value))

    try:
        popt, _ = curve_fit(model, times, concentrations, p0=[2.0e-3], bounds=(1.0e-6, 0.05), maxfev=10000)
        return float(popt[0])
    except Exception:
        valid = concentrations < c_star
        if np.count_nonzero(valid) < 2:
            return 0.0
        slope, _ = np.polyfit(times[valid], np.log(np.maximum(1.0 - concentrations[valid] / c_star, 1.0e-12)), 1)
        return float(max(-slope, 0.0))


def apparent_effective_kla(
    cumulative_transfer_mol_per_m2: float,
    cumulative_driving_force_mol_s_per_m2: float,
) -> float:
    if cumulative_driving_force_mol_s_per_m2 <= 1.0e-16:
        return 0.0
    return float(cumulative_transfer_mol_per_m2 / cumulative_driving_force_mol_s_per_m2)


def solve_1d_transport(
    current: np.ndarray,
    inventory: np.ndarray,
    velocity: np.ndarray,
    diffusivity: np.ndarray,
    dt: float,
    dy: float,
    linear_sink: np.ndarray | None = None,
    source: np.ndarray | None = None,
    dirichlet_bottom: float | None = None,
    dirichlet_top: float | None = None,
) -> np.ndarray:
    ny = len(current)
    linear_sink = np.zeros(ny, dtype=float) if linear_sink is None else np.asarray(linear_sink, dtype=float)
    source = np.zeros(ny, dtype=float) if source is None else np.asarray(source, dtype=float)
    area = 1.0
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs = inventory * current / dt + inventory * source
    for j in range(ny):
        if j == 0 and dirichlet_bottom is not None:
            rows.append(j)
            cols.append(j)
            data.append(1.0)
            rhs[j] = dirichlet_bottom
            continue
        if j == ny - 1 and dirichlet_top is not None:
            rows.append(j)
            cols.append(j)
            data.append(1.0)
            rhs[j] = dirichlet_top
            continue
        diag = inventory[j] / dt + inventory[j] * linear_sink[j]
        if j > 0:
            gamma_l = 0.5 * (diffusivity[j] + diffusivity[j - 1]) * area / dy
            flux_l = 0.5 * (velocity[j] + velocity[j - 1]) * area
            diag += gamma_l + max(flux_l, 0.0)
            rows.append(j)
            cols.append(j - 1)
            data.append(-gamma_l - max(-flux_l, 0.0))
        else:
            gamma_wall = diffusivity[j] * area / dy
            diag += gamma_wall
        if j < ny - 1:
            gamma_u = 0.5 * (diffusivity[j] + diffusivity[j + 1]) * area / dy
            flux_u = 0.5 * (velocity[j] + velocity[j + 1]) * area
            diag += gamma_u + max(-flux_u, 0.0)
            rows.append(j)
            cols.append(j + 1)
            data.append(-gamma_u - max(flux_u, 0.0))
        else:
            gamma_wall = diffusivity[j] * area / dy
            diag += gamma_wall
        rows.append(j)
        cols.append(j)
        data.append(diag)
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(ny, ny))
    return np.asarray(spsolve(matrix, rhs), dtype=float)


def sectionwise_model(
    state: dict[str, Any],
    analysis: dict[str, Any],
    params: dict[str, float],
) -> dict[str, Any]:
    fields = local_transfer_fields(state, params, analysis)
    masks = section_masks(state["grid"])
    section_data: list[dict[str, float]] = []
    for mask in masks:
        weights = np.maximum(state["alpha_l"][mask], 1.0e-8)
        gas_weights = np.maximum(state["alpha_g"][mask], 1.0e-8)
        section_data.append(
            {
                "kla": float(np.average(fields["local_intrinsic_kLa_s_inv"][mask], weights=weights)),
                "d_l": float(np.average(fields["liquid_axial_dispersion_m2_per_s"][mask], weights=weights)),
                "d_g": float(np.average(fields["gas_axial_dispersion_m2_per_s"][mask], weights=gas_weights)),
                "alpha_l": float(np.mean(state["alpha_l"][mask])),
                "alpha_g": float(np.mean(state["alpha_g"][mask])),
                "u_l": float(np.mean(state["u_water"][mask][..., 1])),
                "u_g": float(np.mean(state["u_air"][mask][..., 1])),
                "shape_factor": float(np.average(fields["shape_factor"][mask], weights=weights)),
                "contamination_factor": float(np.average(fields["contamination_factor"][mask], weights=weights)),
            }
        )

    ny = len(section_data)
    c_l = np.zeros(ny, dtype=float)
    y_g = np.full(ny, GAS_INLET_O2_FRACTION, dtype=float)
    dy = float(analysis["geometry_m"]["height"]) / ny
    ug_superficial = float(analysis["superficial_gas_velocity_m_per_s"])
    dt = 0.5
    mean_c_history = []
    mean_y_history = []
    cumulative_uptake = 0.0
    cumulative_inlet_o2 = 0.0
    cumulative_outlet_o2 = 0.0
    cumulative_driving_force = 0.0
    initial_gas_inventory = float(
        np.sum(
            np.array([item["alpha_g"] for item in section_data], dtype=float)
            * GAS_TOTAL_MOLAR_CONCENTRATION
            * np.full(ny, GAS_INLET_O2_FRACTION, dtype=float)
        )
        * dy
    )
    previous_time = 0.0
    for time_value in HISTORY_TIMES:
        if time_value > previous_time:
            span = time_value - previous_time
            steps = max(int(round(span / dt)), 1)
            local_dt = span / steps
            for _ in range(steps):
                kla = np.array([item["kla"] for item in section_data], dtype=float)
                alpha_l = np.array([item["alpha_l"] for item in section_data], dtype=float)
                alpha_g = np.array([item["alpha_g"] for item in section_data], dtype=float)
                d_l = np.array([item["d_l"] for item in section_data], dtype=float)
                d_g = np.array([item["d_g"] for item in section_data], dtype=float)
                u_l = np.array([item["u_l"] for item in section_data], dtype=float)
                u_g = np.array(
                    [max(abs(item["u_g"]), ug_superficial / max(item["alpha_g"], 1.0e-4), 1.0e-4) for item in section_data],
                    dtype=float,
                )
                c_star = OXYGEN_SATURATION_MOL_PER_M3 * np.clip(y_g / GAS_INLET_O2_FRACTION, 0.0, 1.1)
                inventory_l = np.maximum(alpha_l * dy, 1.0e-10)
                c_l = np.clip(
                    solve_1d_transport(
                        c_l,
                        inventory_l,
                        u_l,
                        d_l,
                        local_dt,
                        dy,
                        linear_sink=kla,
                        source=kla * c_star,
                    ),
                    0.0,
                    OXYGEN_SATURATION_MOL_PER_M3,
                )
                transfer = np.maximum(alpha_l * kla * np.maximum(c_star - c_l, 0.0), 0.0)
                inventory_g = np.maximum(alpha_g * GAS_TOTAL_MOLAR_CONCENTRATION * dy, 1.0e-10)
                y_g = np.clip(
                    solve_1d_transport(y_g, inventory_g, u_g, d_g, local_dt, dy, dirichlet_bottom=GAS_INLET_O2_FRACTION),
                    0.0,
                    GAS_INLET_O2_FRACTION,
                )
                y_g = np.clip(y_g - local_dt * transfer / np.maximum(alpha_g * GAS_TOTAL_MOLAR_CONCENTRATION, 1.0e-8), 0.0, GAS_INLET_O2_FRACTION)
                y_g[0] = GAS_INLET_O2_FRACTION
                cumulative_uptake += float(np.sum(transfer) * dy * local_dt)
                cumulative_driving_force += float(np.sum(alpha_l * np.maximum(c_star - c_l, 0.0)) * dy * local_dt)
                cumulative_inlet_o2 += float(u_g[0] * alpha_g[0] * GAS_TOTAL_MOLAR_CONCENTRATION * GAS_INLET_O2_FRACTION * local_dt)
                cumulative_outlet_o2 += float(u_g[-1] * alpha_g[-1] * GAS_TOTAL_MOLAR_CONCENTRATION * y_g[-1] * local_dt)
        previous_time = time_value
        mean_c_history.append(float(np.mean(c_l)))
        mean_y_history.append(float(np.mean(y_g)))

    history = np.asarray(mean_c_history, dtype=float)
    intrinsic = float(np.mean([item["kla"] for item in section_data]))
    curve_fit_effective = fit_global_kla(HISTORY_TIMES, history, OXYGEN_SATURATION_MOL_PER_M3)
    effective = apparent_effective_kla(cumulative_uptake, cumulative_driving_force)
    final_c = c_l.copy()
    final_y = y_g.copy()
    final_gas_inventory = float(
        np.sum(
            np.array([item["alpha_g"] for item in section_data], dtype=float)
            * GAS_TOTAL_MOLAR_CONCENTRATION
            * final_y
        )
        * dy
    )
    ratio = effective / max(intrinsic, 1.0e-12)
    cumulative_gas_sink = cumulative_inlet_o2 - cumulative_outlet_o2 - (final_gas_inventory - initial_gas_inventory)
    closure = abs(cumulative_uptake - cumulative_gas_sink) / max(abs(cumulative_uptake), abs(cumulative_gas_sink), 1.0e-12)
    monotonic_c_penalty = float(np.sum(np.maximum(-(np.diff(final_c)), 0.0) ** 2) / max(len(final_c) - 1, 1))
    monotonic_y_penalty = float(np.sum(np.maximum(np.diff(final_y), 0.0) ** 2) / max(len(final_y) - 1, 1))
    transfer_ratio = effective / max(float(np.mean([item["alpha_g"] for item in section_data])), 1.0e-12)
    objective_terms = {
        "effective_to_intrinsic_ratio": band_penalty(ratio, 0.18, 0.82, 0.10),
        "transfer_ratio_band": band_penalty(transfer_ratio, 0.08, 0.65, 0.10),
        "terminal_uptake_band": band_penalty(float(history[-1] / OXYGEN_SATURATION_MOL_PER_M3), 0.12, 0.90, 0.08),
        "mass_balance_closure": (closure / 0.02) ** 2,
        "monotonic_liquid_uptake": (monotonic_c_penalty / 0.0025) ** 2,
        "monotonic_gas_depletion": (monotonic_y_penalty / 0.0025) ** 2,
    }
    return {
        "parameters": params,
        "objective": float(sum(objective_terms.values())),
        "objective_terms": objective_terms,
        "fitted_effective_kLa_s_inv": effective,
        "curve_fit_effective_kLa_s_inv": curve_fit_effective,
        "mean_intrinsic_kLa_s_inv": intrinsic,
        "fitted_effective_to_intrinsic_ratio": ratio,
        "mean_transfer_ratio_s_inv": transfer_ratio,
        "mean_terminal_uptake_fraction": float(history[-1] / OXYGEN_SATURATION_MOL_PER_M3),
        "mean_terminal_Y_O2_gas": float(final_y[-1]),
        "o2_mass_balance_closure_fraction": closure,
        "cumulative_liquid_o2_uptake_mol_per_m2": cumulative_uptake,
        "cumulative_gas_o2_sink_mol_per_m2": cumulative_gas_sink,
        "cumulative_driving_force_mol_s_per_m2": cumulative_driving_force,
        "history_time_s": HISTORY_TIMES.tolist(),
        "history_mean_C_O2_mol_per_m3": history.tolist(),
        "history_mean_Y_O2_gas": np.asarray(mean_y_history, dtype=float).tolist(),
    }


def calibrate_prescreener(
    winner_state: dict[str, Any],
    winner_analysis: dict[str, Any],
    challenger_state: dict[str, Any],
    challenger_analysis: dict[str, Any],
) -> dict[str, Any]:
    rng = np.random.default_rng(RNG_SEED)
    initial = latin_hypercube(56, PARAMETERS, rng)

    def evaluate(params: dict[str, float]) -> dict[str, Any]:
        winner = sectionwise_model(winner_state, winner_analysis, params)
        challenger = sectionwise_model(challenger_state, challenger_analysis, params)
        envelope_penalty = band_penalty(
            abs(winner["fitted_effective_kLa_s_inv"] - challenger["fitted_effective_kLa_s_inv"]),
            0.0,
            9.0e-4,
            2.5e-4,
        )
        total = winner["objective"] + 0.30 * challenger["objective"] + envelope_penalty
        return {
            "parameters": params,
            "objective": float(total),
            "objective_terms": {
                "winner_internal_consistency": float(winner["objective"]),
                "challenger_internal_consistency": float(challenger["objective"]),
                "hydrodynamic_envelope_width": float(envelope_penalty),
            },
            "winner_summary": winner,
            "challenger_summary": challenger,
        }

    exact = [evaluate(params) for params in initial]
    points = np.asarray([[result["parameters"][spec.name] for spec in PARAMETERS] for result in exact], dtype=float)
    objectives = np.asarray([result["objective"] for result in exact], dtype=float)
    coeffs, *_ = np.linalg.lstsq(quadratic_features(points), objectives, rcond=None)

    dense = latin_hypercube(640, PARAMETERS, rng)
    dense_points = np.asarray([[item[spec.name] for spec in PARAMETERS] for item in dense], dtype=float)
    predicted = quadratic_features(dense_points) @ coeffs
    order = np.argsort(predicted)
    shortlist: list[dict[str, float]] = []
    for idx in order:
        candidate = dense[int(idx)]
        if not shortlist:
            shortlist.append(candidate)
            continue
        min_distance = min(
            math.sqrt(sum((candidate[spec.name] - kept[spec.name]) ** 2 for spec in PARAMETERS)) for kept in shortlist
        )
        if min_distance >= 0.05:
            shortlist.append(candidate)
        if len(shortlist) >= 18:
            break

    exact.extend(evaluate(params) for params in shortlist)
    exact.sort(key=lambda item: item["objective"])
    objective_values = np.asarray([item["objective"] for item in exact], dtype=float)
    objective_floor = float(np.min(objective_values))
    weights = np.exp(-0.5 * (objective_values - objective_floor))
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0 or not np.isfinite(weight_sum):
        weights = np.full(len(exact), 1.0 / max(len(exact), 1), dtype=float)
    else:
        weights /= weight_sum
    posterior = {}
    for spec in PARAMETERS:
        values = [item["parameters"][spec.name] for item in exact]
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
        "strategy": "surrogate-assisted multi-objective prescreener with retained-B1 priority and MGFC envelope robustness penalty",
        "random_seed": RNG_SEED,
        "initial_exact_sample_count": 56,
        "surrogate_shortlist_count": 18,
        "total_exact_evaluations": len(exact),
        "free_parameter_count": len(PARAMETERS),
        "best_fit": exact[0],
        "posterior_parameters": posterior,
        "top_ranked_results": exact[:10],
    }


def row_average(field: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sum(field * weights, axis=(0, 2)) / np.maximum(np.sum(weights, axis=(0, 2)), 1.0e-12)


def solve_transport(state: dict[str, Any], analysis: dict[str, Any], params: dict[str, float]) -> dict[str, Any]:
    grid = state["grid"]
    fields = local_transfer_fields(state, params, analysis)
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
    dy = grid["dy"]

    liquid_weights = np.maximum(state["alpha_l"] * grid["cell_volume"], 1.0e-12)
    gas_weights = np.maximum(state["alpha_g"] * grid["cell_volume"], 1.0e-12)
    alpha_l_row = row_average(state["alpha_l"], liquid_weights)
    alpha_g_row = row_average(state["alpha_g"], gas_weights)
    u_l_row = row_average(state["u_water"][..., 1], liquid_weights)
    ug_superficial = float(analysis["superficial_gas_velocity_m_per_s"])
    u_g_row = np.maximum(
        np.maximum(np.abs(row_average(state["u_air"][..., 1], gas_weights)), ug_superficial / np.maximum(alpha_g_row, 1.0e-4)),
        1.0e-4,
    )
    d_l_row = row_average(fields["liquid_axial_dispersion_m2_per_s"], liquid_weights)
    d_g_row = row_average(fields["gas_axial_dispersion_m2_per_s"], gas_weights)
    kla_row = row_average(fields["local_intrinsic_kLa_s_inv"], liquid_weights)
    ai_row = row_average(fields["interfacial_area_m2_per_m3"], liquid_weights)
    sh_row = row_average(fields["local_Sh"], liquid_weights)
    pe_l_row = row_average(fields["local_Pe_l"], liquid_weights)
    pe_g_row = row_average(fields["local_Pe_g"], gas_weights)
    shape_row = row_average(fields["shape_factor"], liquid_weights)
    contamination_row = row_average(fields["contamination_factor"], liquid_weights)
    d32_row = row_average(state["d32_total"], gas_weights)
    d43_row = row_average(state["d43_total"], gas_weights)
    d20_row = row_average(state["d20_total"], gas_weights)

    current_c = np.zeros(ny, dtype=float)
    current_y = np.full(ny, GAS_INLET_O2_FRACTION, dtype=float)
    c_history = []
    y_history = []
    closure_history = []
    uptake_history = []
    liquid_inventory_history = []
    gas_inventory_history = []
    cumulative_liquid_uptake = 0.0
    cumulative_gas_sink = 0.0
    cumulative_inlet_o2 = 0.0
    cumulative_outlet_o2 = 0.0
    cumulative_driving_force = 0.0
    initial_gas_inventory = float(np.sum(alpha_g_row * GAS_TOTAL_MOLAR_CONCENTRATION * current_y) * dy)
    previous_time = 0.0
    dt = 0.25
    for time_value in HISTORY_TIMES:
        if time_value > previous_time:
            span = time_value - previous_time
            steps = max(int(round(span / dt)), 1)
            local_dt = span / steps
            for _ in range(steps):
                c_star_row = OXYGEN_SATURATION_MOL_PER_M3 * np.clip(current_y / GAS_INLET_O2_FRACTION, 0.0, 1.1)
                liquid_inventory = np.maximum(alpha_l_row * dy, 1.0e-10)
                gas_inventory = np.maximum(alpha_g_row * GAS_TOTAL_MOLAR_CONCENTRATION * dy, 1.0e-10)
                current_c = np.clip(
                    solve_1d_transport(
                        current_c,
                        liquid_inventory,
                        u_l_row,
                        d_l_row,
                        local_dt,
                        dy,
                        linear_sink=kla_row,
                        source=kla_row * c_star_row,
                    ),
                    0.0,
                    OXYGEN_SATURATION_MOL_PER_M3,
                )
                transfer = np.maximum(alpha_l_row * kla_row * np.maximum(c_star_row - current_c, 0.0), 0.0)
                current_y = np.clip(
                    solve_1d_transport(
                        current_y,
                        gas_inventory,
                        u_g_row,
                        d_g_row,
                        local_dt,
                        dy,
                        dirichlet_bottom=GAS_INLET_O2_FRACTION,
                    ),
                    0.0,
                    GAS_INLET_O2_FRACTION,
                )
                current_y = np.clip(
                    current_y - local_dt * transfer / np.maximum(alpha_g_row * GAS_TOTAL_MOLAR_CONCENTRATION, 1.0e-8),
                    0.0,
                    GAS_INLET_O2_FRACTION,
                )
                current_y[0] = GAS_INLET_O2_FRACTION

                cumulative_liquid_uptake += float(np.sum(transfer) * dy * local_dt)
                cumulative_driving_force += float(np.sum(alpha_l_row * np.maximum(c_star_row - current_c, 0.0)) * dy * local_dt)
                cumulative_inlet_o2 += float(u_g_row[0] * alpha_g_row[0] * GAS_TOTAL_MOLAR_CONCENTRATION * GAS_INLET_O2_FRACTION * local_dt)
                cumulative_outlet_o2 += float(u_g_row[-1] * alpha_g_row[-1] * GAS_TOTAL_MOLAR_CONCENTRATION * current_y[-1] * local_dt)

        liquid_inventory_total = float(np.sum(alpha_l_row * current_c) * dy)
        gas_inventory_total = float(np.sum(alpha_g_row * GAS_TOTAL_MOLAR_CONCENTRATION * current_y) * dy)
        cumulative_gas_sink = cumulative_inlet_o2 - cumulative_outlet_o2 - (gas_inventory_total - initial_gas_inventory)
        closure_fraction = abs(cumulative_liquid_uptake - cumulative_gas_sink) / max(
            abs(cumulative_liquid_uptake),
            abs(cumulative_gas_sink),
            1.0e-10,
        )
        c_history.append(current_c.copy())
        y_history.append(current_y.copy())
        closure_history.append(closure_fraction)
        uptake_history.append(cumulative_liquid_uptake)
        liquid_inventory_history.append(liquid_inventory_total)
        gas_inventory_history.append(gas_inventory_total)
        previous_time = time_value

    c_history_array = np.asarray(c_history, dtype=float)
    y_history_array = np.asarray(y_history, dtype=float)
    mean_c_history = np.average(c_history_array, axis=1, weights=np.maximum(alpha_l_row, 1.0e-12))
    mean_y_history = np.average(y_history_array, axis=1, weights=np.maximum(alpha_g_row, 1.0e-12))
    intrinsic_mean = float(np.average(kla_row, weights=np.maximum(alpha_l_row, 1.0e-12)))
    curve_fit_kla = fit_global_kla(HISTORY_TIMES, mean_c_history, OXYGEN_SATURATION_MOL_PER_M3)
    fitted_kla = apparent_effective_kla(cumulative_liquid_uptake, cumulative_driving_force)
    final_c_row = c_history_array[-1]
    final_y_row = y_history_array[-1]
    final_c_star_row = OXYGEN_SATURATION_MOL_PER_M3 * np.clip(final_y_row / GAS_INLET_O2_FRACTION, 0.0, 1.1)

    final_c_field = np.repeat(final_c_row[np.newaxis, :, np.newaxis], nx, axis=0)
    final_c_field = np.repeat(final_c_field, nz, axis=2)
    final_y_field = np.repeat(final_y_row[np.newaxis, :, np.newaxis], nx, axis=0)
    final_y_field = np.repeat(final_y_field, nz, axis=2)
    final_c_star_field = np.repeat(final_c_star_row[np.newaxis, :, np.newaxis], nx, axis=0)
    final_c_star_field = np.repeat(final_c_star_field, nz, axis=2)

    section_summaries = []
    masks = section_masks(grid)
    for section_index, mask in enumerate(masks, start=1):
        liquid_section_weights = np.maximum(liquid_weights[mask], 1.0e-12)
        gas_section_weights = np.maximum(gas_weights[mask], 1.0e-12)
        section_summaries.append(
            {
                "section_id": section_index,
                "y_range_m": [float(SECTION_SPLITS[section_index - 1]), float(SECTION_SPLITS[section_index])],
                "mean_alpha_g": float(np.average(state["alpha_g"][mask], weights=gas_section_weights)),
                "mean_d20_m": float(np.average(state["d20_total"][mask], weights=gas_section_weights)),
                "mean_d32_m": float(np.average(state["d32_total"][mask], weights=gas_section_weights)),
                "mean_d43_m": float(np.average(state["d43_total"][mask], weights=gas_section_weights)),
                "mean_interfacial_area_m2_per_m3": float(np.average(fields["interfacial_area_m2_per_m3"][mask], weights=liquid_section_weights)),
                "mean_intrinsic_kLa_s_inv": float(np.average(fields["local_intrinsic_kLa_s_inv"][mask], weights=liquid_section_weights)),
                "mean_Sh": float(np.average(fields["local_Sh"][mask], weights=liquid_section_weights)),
                "mean_Pe_l": float(np.average(fields["local_Pe_l"][mask], weights=liquid_section_weights)),
                "mean_Pe_g": float(np.average(fields["local_Pe_g"][mask], weights=gas_section_weights)),
                "mean_shape_factor": float(np.average(fields["shape_factor"][mask], weights=liquid_section_weights)),
                "mean_contamination_factor": float(np.average(fields["contamination_factor"][mask], weights=liquid_section_weights)),
                "mean_liquid_axial_dispersion_m2_per_s": float(np.average(fields["liquid_axial_dispersion_m2_per_s"][mask], weights=liquid_section_weights)),
                "mean_gas_axial_dispersion_m2_per_s": float(np.average(fields["gas_axial_dispersion_m2_per_s"][mask], weights=gas_section_weights)),
                "mean_final_C_O2_mol_per_m3": float(np.average(final_c_field[mask], weights=liquid_section_weights)),
                "mean_final_C_O2_star_mol_per_m3": float(np.average(final_c_star_field[mask], weights=gas_section_weights)),
                "mean_final_Y_O2_gas": float(np.average(final_y_field[mask], weights=gas_section_weights)),
            }
        )

    mean_alpha_g = float(np.average(alpha_g_row, weights=np.maximum(alpha_g_row, 1.0e-12)))
    field_arrays = {
        "final_C_O2_mol_per_m3": final_c_field,
        "final_Y_O2_gas": final_y_field,
        "final_C_O2_star_mol_per_m3": final_c_star_field,
        "local_intrinsic_kLa_s_inv": fields["local_intrinsic_kLa_s_inv"],
        "interfacial_area_m2_per_m3": fields["interfacial_area_m2_per_m3"],
        "local_Sh": fields["local_Sh"],
        "liquid_axial_dispersion_m2_per_s": fields["liquid_axial_dispersion_m2_per_s"],
        "gas_axial_dispersion_m2_per_s": fields["gas_axial_dispersion_m2_per_s"],
        "local_Pe_l": fields["local_Pe_l"],
        "local_Pe_g": fields["local_Pe_g"],
        "shape_factor": fields["shape_factor"],
        "contamination_factor": fields["contamination_factor"],
    }
    return {
        "parameters": params,
        "field_history_time_s": HISTORY_TIMES.tolist(),
        "field_history_mean_C_O2_mol_per_m3": mean_c_history.tolist(),
        "field_history_mean_Y_O2_gas": mean_y_history.tolist(),
        "field_history_o2_mass_balance_closure_fraction": closure_history,
        "field_history_cumulative_liquid_uptake_mol_per_m2": uptake_history,
        "field_history_liquid_inventory_mol_per_m2": liquid_inventory_history,
        "field_history_gas_inventory_mol_per_m2": gas_inventory_history,
        "fitted_effective_kLa_s_inv": fitted_kla,
        "curve_fit_effective_kLa_s_inv": curve_fit_kla,
        "mean_intrinsic_kLa_s_inv": intrinsic_mean,
        "fitted_effective_to_intrinsic_ratio": fitted_kla / max(intrinsic_mean, 1.0e-12),
        "mean_transfer_ratio_s_inv": fitted_kla / max(mean_alpha_g, 1.0e-12),
        "mean_terminal_uptake_fraction": float(mean_c_history[-1] / OXYGEN_SATURATION_MOL_PER_M3),
        "mean_terminal_Y_O2_gas": float(mean_y_history[-1]),
        "o2_mass_balance_closure_fraction": float(closure_history[-1]),
        "cumulative_liquid_o2_uptake_mol_per_m2": float(cumulative_liquid_uptake),
        "cumulative_gas_o2_sink_mol_per_m2": float(cumulative_gas_sink),
        "cumulative_driving_force_mol_s_per_m2": float(cumulative_driving_force),
        "saturation_C_O2_mol_per_m3": OXYGEN_SATURATION_MOL_PER_M3,
        "inlet_Y_O2_gas": GAS_INLET_O2_FRACTION,
        "section_summaries": section_summaries,
        "field_summary": {
            "final_mean_C_O2_mol_per_m3": float(mean_c_history[-1]),
            "final_p05_C_O2_mol_per_m3": float(np.quantile(final_c_field, 0.05)),
            "final_p95_C_O2_mol_per_m3": float(np.quantile(final_c_field, 0.95)),
            "final_mean_Y_O2_gas": float(mean_y_history[-1]),
            "final_p05_Y_O2_gas": float(np.quantile(final_y_field, 0.05)),
            "final_p95_Y_O2_gas": float(np.quantile(final_y_field, 0.95)),
        },
        "machine_readable_diagnostics": {
            "k_La_s_inv": {
                "effective": float(fitted_kla),
                "curve_fit_effective": float(curve_fit_kla),
                "intrinsic_mean": float(intrinsic_mean),
                "effective_to_intrinsic_ratio": float(fitted_kla / max(intrinsic_mean, 1.0e-12)),
            },
            "interfacial_area_m2_per_m3": {
                "mean": float(np.average(ai_row, weights=np.maximum(alpha_l_row, 1.0e-12))),
                "sectionwise": [float(item["mean_interfacial_area_m2_per_m3"]) for item in section_summaries],
            },
            "gas_depletion": {
                "terminal_mean_Y_O2_gas": float(mean_y_history[-1]),
                "sectionwise_Y_O2_gas": [float(item["mean_final_Y_O2_gas"]) for item in section_summaries],
            },
            "liquid_uptake": {
                "terminal_mean_C_O2_mol_per_m3": float(mean_c_history[-1]),
                "sectionwise_C_O2_mol_per_m3": [float(item["mean_final_C_O2_mol_per_m3"]) for item in section_summaries],
            },
            "transport_descriptors": {
                "mean_Sh": float(np.average(sh_row, weights=np.maximum(alpha_l_row, 1.0e-12))),
                "mean_Pe_l": float(np.average(pe_l_row, weights=np.maximum(alpha_l_row, 1.0e-12))),
                "mean_Pe_g": float(np.average(pe_g_row, weights=np.maximum(alpha_g_row, 1.0e-12))),
                "mean_shape_factor": float(np.average(shape_row, weights=np.maximum(alpha_l_row, 1.0e-12))),
                "mean_contamination_factor": float(np.average(contamination_row, weights=np.maximum(alpha_l_row, 1.0e-12))),
            },
            "pbm_moments": {
                "mean_d20_m": float(np.average(d20_row, weights=np.maximum(alpha_g_row, 1.0e-12))),
                "mean_d32_m": float(np.average(d32_row, weights=np.maximum(alpha_g_row, 1.0e-12))),
                "mean_d43_m": float(np.average(d43_row, weights=np.maximum(alpha_g_row, 1.0e-12))),
            },
            "o2_mass_balance_closure_fraction": float(closure_history[-1]),
        },
        "field_arrays": field_arrays,
    }


def build_route_payload(
    analysis: dict[str, Any],
    samt_payload: dict[str, Any],
    prescreener: dict[str, Any],
    confirmation: dict[str, Any],
    envelope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inherited = samt_payload["new_model_reference"]
    limitations = [
        "The dissolved-oxygen route remains a near-coupled species continuation on frozen hydrodynamics rather than a fully coupled reactive CFD branch.",
        "The retained route still inherits the thin-3D structural limitation of B1, so the species field cannot remove the unresolved spanwise-structure question.",
        "Shape and contamination effects are bounded using PBM-informed and literature-informed corrections rather than a resolved surfactant field or direct interfacial mobility solve.",
    ]
    if envelope is not None:
        limitations.append("Hydrodynamic uncertainty is bounded only by retained B1 and the MGFC challenger envelope in this pass.")
    effective_gain = float(confirmation["fitted_effective_kLa_s_inv"]) - float(inherited["effective_kLa_s_inv"])
    verdict = "bounded_nonimproving_near_coupled_continuation"
    if (
        effective_gain > 0.0
        and confirmation["o2_mass_balance_closure_fraction"] <= 0.03
        and 0.05 <= confirmation["fitted_effective_to_intrinsic_ratio"] <= 0.85
        and confirmation["mean_terminal_uptake_fraction"] >= 0.10
    ):
        verdict = "positive_near_coupled_species_upgrade"
    return {
        "method_id": "HB-URCAPA-TPBM-DOX-CPL",
        "human_readable_name": "near-coupled dissolved-oxygen transport with gas-side depletion on frozen hydrodynamics",
        "acronym": "DOX-CPL",
        "winner_run_id": str(analysis["run_id"]),
        "classification": "near-coupled transient dissolved-oxygen transport with gas-side oxygen depletion on frozen hydrodynamics",
        "hydrodynamic_basis": {
            "retained_winner_run_id": str(analysis["run_id"]),
            "retained_winner_score": float(analysis["final_ranking_score"]),
            "retained_winner_bulk_relative_error": float(analysis["bulk_holdup"]["relative_error"]),
            "retained_winner_gas_ipe": float(analysis["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "retained_winner_velocity_ipe": float(analysis["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
        },
        "inherited_transfer_basis": {
            "source_method_id": str(samt_payload["method_id"]),
            "shape_gain": float(samt_payload["best_fit"]["parameters"]["shape_gain"]),
            "contamination_gain": float(samt_payload["best_fit"]["parameters"]["contamination_gain"]),
            "sparger_dispersion_gain": float(samt_payload["best_fit"]["parameters"]["sparger_dispersion_gain"]),
            "intrinsic_kLa_s_inv": float(inherited["intrinsic_kLa_s_inv"]),
            "effective_kLa_s_inv": float(inherited["effective_kLa_s_inv"]),
        },
        "theoretical_upgrades": [
            "transient liquid-phase C_O2 solve",
            "gas-side Y_O2 depletion and composition evolution",
            "PBM-derived d20, d32, d43, and interfacial area",
            "dynamic Sherwood formulation from local slip, Reynolds, Schmidt, and bubble size",
            "bounded shape correction from bubble-deformation literature",
            "bounded contamination and mobility correction from contaminated-bubble evidence",
            "dual liquid/gas axial-dispersion transport with MGFC uncertainty envelope",
        ],
        "prescreener": prescreener,
        "confirmation": {key: value for key, value in confirmation.items() if key != "field_arrays"},
        "hydrodynamic_envelope": envelope,
        "literature_anchors": [
            {
                "label": "Nizovtseva 2025 shape-aware Sherwood guidance",
                "metric": "fitted_effective_to_intrinsic_ratio",
                "target_band": [0.18, 0.82],
            },
            {
                "label": "Nedeltchev 2025/2026 oxygen-transfer comparator band",
                "metric": "mean_transfer_ratio_s_inv",
                "target_band": [0.08, 0.65],
            },
            {
                "label": "Omidi and Baumann 2025 coupled species framing",
                "metric": "o2_mass_balance_closure_fraction",
                "target_upper": 0.03,
            },
        ],
        "positive_result_statement": (
            "DOX-CPL replaces the old one-way surrogate with a real transient dissolved-oxygen solve that evolves liquid "
            "C_O2 and gas-side Y_O2 together on the retained B1 hydrodynamics. In this bounded pass it improves mechanistic "
            "consistency and diagnostics, and the repaired audit now reports a depletion-aware apparent transfer coefficient "
            "plus a real gas-phase mass-balance closure instead of a tautological zero-closure value. It still does not "
            "outperform the earlier screened transfer level strongly enough to justify a stronger species-validation claim."
        ),
        "scientific_verdict": verdict,
        "limitations": limitations,
    }


def write_field_summary(path: Path, state: dict[str, Any], confirmation: dict[str, Any]) -> None:
    grid = state["grid"]
    x = grid["x"].reshape(-1)
    y = grid["y"].reshape(-1)
    z = grid["z"].reshape(-1)
    final_c = confirmation["field_arrays"]["final_C_O2_mol_per_m3"].reshape(-1)
    final_y = confirmation["field_arrays"]["final_Y_O2_gas"].reshape(-1)
    c_star = confirmation["field_arrays"]["final_C_O2_star_mol_per_m3"].reshape(-1)
    local_kla = confirmation["field_arrays"]["local_intrinsic_kLa_s_inv"].reshape(-1)
    ai = confirmation["field_arrays"]["interfacial_area_m2_per_m3"].reshape(-1)
    sh = confirmation["field_arrays"]["local_Sh"].reshape(-1)
    liquid_disp = confirmation["field_arrays"]["liquid_axial_dispersion_m2_per_s"].reshape(-1)
    gas_disp = confirmation["field_arrays"]["gas_axial_dispersion_m2_per_s"].reshape(-1)
    pe_l = confirmation["field_arrays"]["local_Pe_l"].reshape(-1)
    pe_g = confirmation["field_arrays"]["local_Pe_g"].reshape(-1)
    shape_factor = confirmation["field_arrays"]["shape_factor"].reshape(-1)
    contamination_factor = confirmation["field_arrays"]["contamination_factor"].reshape(-1)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "x_m",
                "y_m",
                "z_m",
                "C_O2_liq_mol_per_m3",
                "Y_O2_gas",
                "C_O2_star_mol_per_m3",
                "intrinsic_kLa_s_inv",
                "interfacial_area_m2_per_m3",
                "Sh",
                "D_ax_l_m2_per_s",
                "D_ax_g_m2_per_s",
                "Pe_l",
                "Pe_g",
                "shape_factor",
                "contamination_factor",
            ]
        )
        for row in zip(
            x,
            y,
            z,
            final_c,
            final_y,
            c_star,
            local_kla,
            ai,
            sh,
            liquid_disp,
            gas_disp,
            pe_l,
            pe_g,
            shape_factor,
            contamination_factor,
        ):
            writer.writerow([f"{value:.8e}" for value in row])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner-analysis", required=True)
    parser.add_argument("--challenger-analysis", required=True)
    parser.add_argument("--samt-axd", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-comparison", required=True)
    parser.add_argument("--output-fields", required=True)
    parser.add_argument("--output-envelope-fields", required=True)
    parser.add_argument("--output-prediction", required=True)
    args = parser.parse_args()

    winner_analysis = load_json(Path(args.winner_analysis))
    challenger_analysis = load_json(Path(args.challenger_analysis))
    samt_payload = load_json(Path(args.samt_axd))

    winner_state = build_hydrodynamic_state(winner_analysis, samt_payload)
    challenger_state = build_hydrodynamic_state(challenger_analysis, samt_payload)
    prescreener = calibrate_prescreener(winner_state, winner_analysis, challenger_state, challenger_analysis)
    best_params = prescreener["best_fit"]["parameters"]

    winner_confirmation = solve_transport(winner_state, winner_analysis, best_params)
    challenger_confirmation = solve_transport(challenger_state, challenger_analysis, best_params)

    envelope = {
        "challenger_run_id": str(challenger_analysis["run_id"]),
        "challenger_score": float(challenger_analysis["final_ranking_score"]),
        "challenger_bulk_relative_error": float(challenger_analysis["bulk_holdup"]["relative_error"]),
        "challenger_gas_ipe": float(challenger_analysis["primary_direct_metrics"]["gas_profile_integrated_error"]),
        "challenger_velocity_ipe": float(challenger_analysis["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
        "challenger_confirmation": {key: value for key, value in challenger_confirmation.items() if key != "field_arrays"},
        "effective_kLa_envelope_s_inv": [
            float(min(winner_confirmation["fitted_effective_kLa_s_inv"], challenger_confirmation["fitted_effective_kLa_s_inv"])),
            float(max(winner_confirmation["fitted_effective_kLa_s_inv"], challenger_confirmation["fitted_effective_kLa_s_inv"])),
        ],
        "terminal_uptake_envelope": [
            float(min(winner_confirmation["mean_terminal_uptake_fraction"], challenger_confirmation["mean_terminal_uptake_fraction"])),
            float(max(winner_confirmation["mean_terminal_uptake_fraction"], challenger_confirmation["mean_terminal_uptake_fraction"])),
        ],
        "mean_Y_O2_envelope": [
            float(min(winner_confirmation["mean_terminal_Y_O2_gas"], challenger_confirmation["mean_terminal_Y_O2_gas"])),
            float(max(winner_confirmation["mean_terminal_Y_O2_gas"], challenger_confirmation["mean_terminal_Y_O2_gas"])),
        ],
        "B1_vs_MGFC_envelope_width": {
            "effective_kLa_s_inv": float(abs(winner_confirmation["fitted_effective_kLa_s_inv"] - challenger_confirmation["fitted_effective_kLa_s_inv"])),
            "terminal_uptake_fraction": float(abs(winner_confirmation["mean_terminal_uptake_fraction"] - challenger_confirmation["mean_terminal_uptake_fraction"])),
            "terminal_Y_O2_gas": float(abs(winner_confirmation["mean_terminal_Y_O2_gas"] - challenger_confirmation["mean_terminal_Y_O2_gas"])),
        },
    }

    payload = build_route_payload(winner_analysis, samt_payload, prescreener, winner_confirmation, envelope=envelope)
    Path(args.output_json).write_text(json.dumps(payload, indent=2) + "\n")

    output_fields_path = (ROOT / args.output_fields) if not Path(args.output_fields).is_absolute() else Path(args.output_fields)
    prediction_payload = {
        "run_id": "hburcapa_tpbm_b1_dox_cpl",
        "method_id": "HB-URCAPA-TPBM-DOX-CPL",
        "classification": "near-coupled transient dissolved-oxygen transport with gas-side oxygen depletion on frozen hydrodynamics",
        "case_dir": str(winner_analysis["case_dir"]),
        "field_summary_csv": str(output_fields_path.relative_to(ROOT)),
        "fitted_effective_kLa_s_inv": float(winner_confirmation["fitted_effective_kLa_s_inv"]),
        "mean_terminal_uptake_fraction": float(winner_confirmation["mean_terminal_uptake_fraction"]),
        "mean_terminal_Y_O2_gas": float(winner_confirmation["mean_terminal_Y_O2_gas"]),
        "o2_mass_balance_closure_fraction": float(winner_confirmation["o2_mass_balance_closure_fraction"]),
        "saturation_C_O2_mol_per_m3": float(winner_confirmation["saturation_C_O2_mol_per_m3"]),
    }
    Path(args.output_prediction).write_text(json.dumps(prediction_payload, indent=2) + "\n")

    comparison_payload = {
        "method_id": "HB-URCAPA-TPBM-DOX-CPL",
        "old_surrogate_effective_kLa_s_inv": float(samt_payload["old_surrogate_reference"]["effective_kLa_s_inv"]),
        "samt_axd_effective_kLa_s_inv": float(samt_payload["new_model_reference"]["effective_kLa_s_inv"]),
        "dox_cpl_effective_kLa_s_inv": float(winner_confirmation["fitted_effective_kLa_s_inv"]),
        "dox_cpl_terminal_uptake_fraction": float(winner_confirmation["mean_terminal_uptake_fraction"]),
        "dox_cpl_terminal_Y_O2_gas": float(winner_confirmation["mean_terminal_Y_O2_gas"]),
        "dox_cpl_o2_mass_balance_closure_fraction": float(winner_confirmation["o2_mass_balance_closure_fraction"]),
        "mgfc_effective_kLa_s_inv": float(challenger_confirmation["fitted_effective_kLa_s_inv"]),
        "effective_kLa_gain_vs_old_surrogate": float(
            winner_confirmation["fitted_effective_kLa_s_inv"] - float(samt_payload["old_surrogate_reference"]["effective_kLa_s_inv"])
        ),
        "effective_kLa_gain_vs_samt_axd_effective": float(
            winner_confirmation["fitted_effective_kLa_s_inv"] - float(samt_payload["new_model_reference"]["effective_kLa_s_inv"])
        ),
        "hydrodynamic_envelope_width_s_inv": float(
            abs(winner_confirmation["fitted_effective_kLa_s_inv"] - challenger_confirmation["fitted_effective_kLa_s_inv"])
        ),
    }
    Path(args.output_comparison).write_text(json.dumps(comparison_payload, indent=2) + "\n")

    write_field_summary(Path(args.output_fields), winner_state, winner_confirmation)
    write_field_summary(Path(args.output_envelope_fields), challenger_state, challenger_confirmation)


if __name__ == "__main__":
    main()
