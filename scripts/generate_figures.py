#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "figure.titlesize": 12,
    }
)

COLORS = {
    "baseline": "#0b525b",
    "improved": "#2a6fbb",
    "seed_winner": "#5b8e7d",
    "winner": "#3a7d44",
    "bayes_alt": "#f4a259",
    "hb_b2": "#f4a259",
    "latest_theory": "#b23a48",
    "rpmc_l1": "#8c1c13",
    "rpmc_l2": "#bf4342",
    "scbit_e1": "#b23a48",
    "hbdi_c1": "#d17c0b",
    "hbdi_c2": "#e76f51",
    "comparator": "#b15e3e",
    "rdmc": "#6f2dbd",
    "fixed_poly": "#8f5c99",
    "quasi3d": "#4d908e",
    "structural_confirmation": "#2f7f75",
    "sizegroup": "#c17c00",
    "clmcd_h1": "#8b5e34",
    "clmcd_h2": "#bc6c25",
    "ccibmorph_j1": "#9c6644",
    "ccibmorph_j2": "#c77d36",
}

SHORT_TAGS = {
    "Baseline": "Base",
    "Legacy mono comparator": "Mono",
    "Point-calibrated TPBM": "A4",
    "Retained winner": "B1",
    "Bias-aware HB alternative": "B2",
    "Pressure-anchored PACFFC": "M1",
    "Pressure-anchored PACFFC fallback": "M2",
    "HB alternative": "B2",
    "RPMC-L1": "L1",
    "RPMC-L2": "L2",
    "Source-aware C1": "C1",
    "Source-aware C2": "C2",
    "Contamination-drag H1": "H1",
    "Contamination-drag H2": "H2",
    "Thin-3D mono comparator": "T3D",
    "Richer spanwise continuation": "D1",
    "Wider thin-3D confirmation": "N1",
    "Contamination-drag H1": "H1",
    "Contamination-drag H2": "H2",
    "CCIB-Morph J1": "J1",
    "CCIB-Morph J2": "J2",
    "URCAPA-FB-RDMC": "RDMC",
    "Static fixed-poly": "FP2",
    "Static size-group": "SG",
}


def load_analysis(path: Path | None) -> dict[str, object] | None:
    if path is None:
        return None
    data = json.loads(path.read_text())
    data["_source"] = str(path)
    return data


def load_history(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times = []
    values = []
    with path.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            times.append(float(row["time"]))
            values.append(float(row["liquid_bed_gas_holdup"]))
    return np.array(times, dtype=float), np.array(values, dtype=float)


def load_benchmark_profile(profile_key: str) -> dict[str, np.ndarray]:
    registry = json.loads((ROOT / "literature" / "extracted_data" / "benchmark_registry.json").read_text())
    entries = list(registry.get("primary_direct_experimental_profiles", []))
    match = next((item for item in entries if str(item.get("profile_key")) == profile_key), None)
    if match is None:
        raise RuntimeError(f"No benchmark registry entry found for profile '{profile_key}'.")
    csv_path = ROOT / "literature" / "extracted_data" / str(match["reference_file"])
    rows = list(csv.DictReader(csv_path.open()))
    x = np.array([float(row["x_m"]) for row in rows], dtype=float)
    y = np.array([float(row[str(match["reference_field"])]) for row in rows], dtype=float)
    uncertainty_field = str(match.get("uncertainty_field", "")).strip()
    if uncertainty_field:
        uncertainty = np.array([max(float(row.get(uncertainty_field, 0.0) or 0.0), 1.0e-6) for row in rows], dtype=float)
    else:
        uncertainty = np.full_like(y, 1.0)
    return {
        "x": x,
        "y": y,
        "uncertainty": uncertainty,
        "reference_label": np.array([str(match.get("reference_label", ""))]),
    }


def savefig(fig: plt.Figure, output_dir: Path, filename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / filename, bbox_inches="tight")


def write_json(output_dir: Path, filename: str, payload: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / filename).write_text(json.dumps(payload, indent=2))


def case_payloads(args: argparse.Namespace) -> list[tuple[str, str, dict[str, object]]]:
    payloads: list[tuple[str, str, dict[str, object]]] = []
    seen_run_ids: set[str] = set()
    for key, label in (
        ("baseline", "Baseline"),
        ("improved", "Legacy mono comparator"),
        ("seed_winner", "Point-calibrated TPBM"),
        ("winner", "Retained winner"),
        ("bayes_alt", "Bias-aware HB alternative"),
        ("latest_theory", "Latest theory"),
        ("comparator", "Thin-3D mono comparator"),
        ("rdmc", "URCAPA-FB-RDMC"),
        ("fixed_poly", "Static fixed-poly"),
        ("quasi3d", "Richer spanwise continuation"),
        ("structural_confirmation", "Wider thin-3D confirmation"),
        ("sizegroup", "Static size-group"),
    ):
        data = load_analysis(Path(getattr(args, key))) if getattr(args, key) else None
        if data is not None:
            run_id = str(data.get("run_id", ""))
            if run_id and run_id in seen_run_ids:
                continue
            if key == "latest_theory":
                _, label = posterior_case_key_label(run_id)
            payloads.append((key, label, data))
            seen_run_ids.add(run_id)
    if args.posterior:
        posterior = json.loads(Path(args.posterior).read_text())
        for item in posterior.get("actual_runs", []):
            analysis_path = ROOT / str(item.get("analysis_path", ""))
            if not analysis_path.exists():
                continue
            data = load_analysis(analysis_path)
            if data is None:
                continue
            run_id = str(data.get("run_id", ""))
            if run_id in seen_run_ids:
                continue
            key, label = posterior_case_key_label(run_id)
            payloads.append((key, label, data))
            seen_run_ids.add(run_id)
    return payloads


def posterior_case_key_label(run_id: str) -> tuple[str, str]:
    if run_id.startswith("rpmc2rp_l1_"):
        return "rpmc_l1", "RPMC-L1"
    if run_id.startswith("rpmc2rp_l2_"):
        return "rpmc_l2", "RPMC-L2"
    if run_id.startswith("mgfc_tpbm_m1_"):
        return "latest_theory", "Pressure-anchored PACFFC"
    if run_id.startswith("mgfc_tpbm_m2_"):
        return "latest_theory", "Pressure-anchored PACFFC fallback"
    if "_c1_" in run_id:
        return "hbdi_c1", "Source-aware C1"
    if "_c2_" in run_id:
        return "hbdi_c2", "Source-aware C2"
    if "_h1_" in run_id:
        return "clmcd_h1", "Contamination-drag H1"
    if "_h2_" in run_id:
        return "clmcd_h2", "Contamination-drag H2"
    if "_j1_" in run_id:
        return "ccibmorph_j1", "CCIB-Morph J1"
    if "_j2_" in run_id:
        return "ccibmorph_j2", "CCIB-Morph J2"
    if "_e1_" in run_id:
        return "scbit_e1", "SCBIT continuation"
    if "_b2_" in run_id:
        return "hb_b2", "HB alternative"
    return "bayes_alt", run_id


def subset_cases(
    cases: list[tuple[str, str, dict[str, object]]],
    allowed_keys: set[str],
) -> list[tuple[str, str, dict[str, object]]]:
    return [item for item in cases if item[0] in allowed_keys]


def short_tag(label: str) -> str:
    return SHORT_TAGS.get(label, label)


def candidate_tag(run_id: str) -> str:
    if run_id.startswith("mgfc_tpbm_m1_"):
        return "M1"
    if run_id.startswith("mgfc_tpbm_m2_"):
        return "M2"
    if run_id.startswith("baseline_"):
        return "Base"
    if run_id.startswith("pipaac_mono3"):
        return "M3"
    if "_a3_" in run_id:
        return "A3"
    if run_id.startswith("urcapa_tpbm_dap_a_"):
        return "A"
    if "_a4_" in run_id:
        return "A4"
    if run_id.startswith("rpmc2rp_l1_"):
        return "L1"
    if run_id.startswith("rpmc2rp_l2_"):
        return "L2"
    if "_b1_" in run_id:
        return "B1"
    if "_b2_" in run_id:
        return "B2"
    if "_c1_" in run_id:
        return "C1"
    if "_c2_" in run_id:
        return "C2"
    if "_d1_" in run_id:
        return "D1"
    if "_e1_" in run_id:
        return "E1"
    if "_h1_" in run_id:
        return "H1"
    if "_h2_" in run_id:
        return "H2"
    if "_j1_" in run_id:
        return "J1"
    if "_j2_" in run_id:
        return "J2"
    if "_k1_" in run_id:
        return "K1"
    if "_k2_" in run_id:
        return "K2"
    if "_m1_" in run_id:
        return "M1"
    if "_m2_" in run_id:
        return "M2"
    if run_id.startswith("hbspan4_tpbm_n1_"):
        return "N1"
    if "_f1_" in run_id:
        return "F1"
    if "_f2_" in run_id:
        return "F2"
    if "_g1_" in run_id:
        return "G1"
    if run_id.startswith("thin3d_"):
        return "T3D"
    if run_id.startswith("urcapa_fb_rdmc_"):
        return "RDMC"
    if run_id.startswith("fixedpoly"):
        return "FP2"
    if run_id.startswith("sizegroup"):
        return "SG"
    return run_id


def direct_metric(case: dict[str, object], key: str, fallback_profile_key: str | None = None) -> float:
    direct_metrics = case.get("primary_direct_metrics", {})
    if isinstance(direct_metrics.get(key), (int, float)):
        return float(direct_metrics[key])
    if fallback_profile_key is not None:
        if key.endswith("integrated_error"):
            return float(case["profiles"][fallback_profile_key]["integrated_profile_error"])
    return math.nan


def gas_ipe(case: dict[str, object]) -> float:
    return direct_metric(case, "gas_profile_integrated_error", "gas_holdup_z0p25")


def velocity_ipe(case: dict[str, object]) -> float:
    return direct_metric(case, "liquid_velocity_integrated_error", "liquid_velocity_z0p25")


def ranked_direct_case(case: dict[str, object]) -> bool:
    return (
        bool(case.get("feasibility_gate", {}).get("admissible", False))
        and bool(case.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False))
        and bool(case.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False))
    )


def pareto_plot_cases(cases: list[tuple[str, str, dict[str, object]]]) -> list[tuple[str, str, dict[str, object]]]:
    return [(key, label, analysis) for key, label, analysis in cases if ranked_direct_case(analysis)]


def pareto_front(cases: list[tuple[str, str, dict[str, object]]]) -> list[str]:
    front: list[str] = []
    for _, _, case in cases:
        dominated = any(
            other.get("run_id") != case.get("run_id")
            and gas_ipe(other) <= gas_ipe(case)
            and velocity_ipe(other) <= velocity_ipe(case)
            and (
                gas_ipe(other) < gas_ipe(case)
                or velocity_ipe(other) < velocity_ipe(case)
            )
            for _, _, other in cases
        )
        if not dominated:
            front.append(str(case["run_id"]))
    return front


def add_profile(
    ax: plt.Axes,
    analysis: dict[str, object],
    key: str,
    label: str,
    color: str,
    ylabel: str,
    show_reference: bool = False,
) -> None:
    profile = analysis["profiles"][key]
    x = np.array(profile["reference_x_m"], dtype=float)
    mean = np.array(profile["mean"], dtype=float)
    ci = np.array(profile["ci95"], dtype=float)
    ax.plot(x, mean, color=color, linewidth=2.2, label=label)
    ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.14)
    if show_reference:
        ax.scatter(
            x,
            np.array(profile["reference"], dtype=float),
            color="white",
            marker="o",
            s=30,
            edgecolor="black",
            linewidth=1.0,
            label="Benchmark",
            zorder=4,
        )
    ax.set_xlabel("Horizontal coordinate x [m]")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)


def build_history_figure(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    reference = None
    for key, label, analysis in cases:
        times, values = load_history(Path(analysis["history_csv"]))
        reference = float(analysis["bulk_holdup"]["reference_value"])
        ax.plot(times, values, linewidth=2.2, color=COLORS[key], label=label)
    if reference is not None:
        ax.axhline(reference, color="#444444", linestyle="--", linewidth=1.3, label="Benchmark reference")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Liquid-bed gas holdup [-]")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    for output_dir in output_dirs:
        savefig(fig, output_dir, "corrected_bed_holdup_history.pdf")
    plt.close(fig)


def build_profile_figures(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
    for axis, profile_key, ylabel in (
        (axes[0], "gas_holdup_z0p25", "Gas holdup at z = 0.25 m [-]"),
        (axes[1], "gas_holdup_z0p40", "Gas holdup at z = 0.40 m [-]"),
    ):
        for index, (key, label, analysis) in enumerate(cases):
            add_profile(
                axis,
                analysis,
                profile_key,
                label,
                COLORS[key],
                ylabel,
                show_reference=index == 0,
            )
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    for output_dir in output_dirs:
        savefig(fig, output_dir, "gas_holdup_profile_validation.pdf")
    plt.close(fig)


def build_sommer_direct_overlays(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    preferred_keys = {"seed_winner", "winner", "latest_theory"}
    selected = [item for item in cases if item[0] in preferred_keys]
    if not selected:
        selected = cases[:3]

    configs = [
        (
            "gas_holdup",
            [("gas_holdup_z0p25", "z = 0.25 m"), ("gas_holdup_z0p40", "z = 0.40 m")],
            "Gas holdup [-]",
            "sommer_gas_holdup_direct_overlay.pdf",
        ),
        (
            "velocity",
            [("liquid_velocity_z0p25", "z = 0.25 m"), ("liquid_velocity_z0p40", "z = 0.40 m")],
            "Liquid axial velocity [m/s]",
            "sommer_liquid_velocity_direct_overlay.pdf",
        ),
    ]

    for family, plane_configs, ylabel, filename in configs:
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(12.2, 7.2),
            constrained_layout=True,
            gridspec_kw={"height_ratios": [3.1, 1.25]},
            sharex="col",
        )
        manifest = {"family": family, "planes": []}
        for column, (profile_key, plane_label) in enumerate(plane_configs):
            overlay_ax = axes[0, column]
            residual_ax = axes[1, column]
            benchmark = load_benchmark_profile(profile_key)
            residual_series: list[np.ndarray] = []
            overlay_ax.fill_between(
                benchmark["x"],
                benchmark["y"] - benchmark["uncertainty"],
                benchmark["y"] + benchmark["uncertainty"],
                color="#d9d9d9",
                alpha=0.65,
                label="Sommer uncertainty band",
                zorder=1,
            )
            overlay_ax.errorbar(
                benchmark["x"],
                benchmark["y"],
                yerr=benchmark["uncertainty"],
                color="black",
                linestyle="none",
                linewidth=0.9,
                marker="o",
                markersize=2.7,
                capsize=2.0,
                label="Sommer benchmark",
                zorder=4,
            )

            plane_manifest = {"profile_key": profile_key, "case_residual_extrema": {}}
            for index, (key, label, analysis) in enumerate(selected):
                profile = analysis["profiles"][profile_key]
                x = np.array(profile["reference_x_m"], dtype=float)
                mean = np.array(profile["mean"], dtype=float)
                ci = np.array(profile["ci95"], dtype=float)
                if family == "gas_holdup":
                    residual_values = mean - benchmark["y"]
                else:
                    residual_values = (mean - benchmark["y"]) / np.maximum(benchmark["uncertainty"], 1.0e-6)
                residual_series.append(residual_values)
                overlay_ax.plot(x, mean, color=COLORS[key], linewidth=2.1, label=label, zorder=3)
                overlay_ax.fill_between(x, mean - ci, mean + ci, color=COLORS[key], alpha=0.12, zorder=2)
                plane_manifest["case_residual_extrema"][label] = {
                    "min": float(np.min(residual_values)),
                    "max": float(np.max(residual_values)),
                }

            if family == "gas_holdup":
                for (key, label, analysis), residual_values in zip(selected, residual_series):
                    residual_ax.plot(x, residual_values, color=COLORS[key], linewidth=1.9, label=label)
            else:
                reference_mask = benchmark["y"] > np.maximum(2.5 * benchmark["uncertainty"], 5.0e-4)
                visible_values: list[float] = []
                for values in residual_series:
                    if np.any(reference_mask):
                        visible_values.extend(np.abs(values[reference_mask]).tolist())
                    else:
                        visible_values.extend(np.abs(values).tolist())
                residual_cap = max(3.0, float(np.quantile(visible_values, 0.95))) if visible_values else 3.0
                residual_cap = min(residual_cap, 25.0)

                for (key, label, analysis), residual_values in zip(selected, residual_series):
                    clipped_residual = np.clip(residual_values, -residual_cap, residual_cap)
                    residual_ax.plot(x, clipped_residual, color=COLORS[key], linewidth=1.9, label=label)

            overlay_ax.set_title(f"{plane_label}")
            overlay_ax.set_ylabel(ylabel)
            overlay_ax.grid(alpha=0.24)
            overlay_ax.ticklabel_format(axis="both", style="plain", useOffset=False)
            residual_ax.axhline(0.0, color="#222222", linewidth=1.0)
            residual_ax.set_xlabel("Horizontal coordinate x [m]")
            if family == "gas_holdup":
                residual_ax.set_ylabel("Residual [-]")
            else:
                residual_ax.axhline(1.0, color="#7f0000", linestyle="--", linewidth=0.95)
                residual_ax.axhline(-1.0, color="#7f0000", linestyle="--", linewidth=0.95)
                residual_ax.set_ylabel("Norm. resid. [-], clipped")
                residual_ax.set_ylim(-1.08 * residual_cap, 1.08 * residual_cap)
                if any(np.any(np.abs(values) > residual_cap) for values in residual_series):
                    residual_ax.text(
                        0.98,
                        0.92,
                        rf"clipped at $\pm${residual_cap:.1f}",
                        transform=residual_ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=8.5,
                        color="#444444",
                    )
            residual_ax.grid(alpha=0.24)
            residual_ax.ticklabel_format(axis="both", style="plain", useOffset=False)
            if family != "gas_holdup":
                plane_manifest["residual_display_cap"] = float(residual_cap)
            manifest["planes"].append(plane_manifest)
        axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
        for output_dir in output_dirs:
            savefig(fig, output_dir, filename)
            write_json(output_dir, filename.replace(".pdf", "_manifest.json"), manifest)
        plt.close(fig)


def build_stationarity_and_sufficiency(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    labels = [short_tag(label) for _, label, _ in cases]
    y = np.arange(len(cases))
    bulk_counts = [int(case.get("time_window_samples", {}).get("bulk_holdup_samples", 0)) for _, _, case in cases]
    profile_counts = [int(case.get("time_window_samples", {}).get("profile_snapshots", 0)) for _, _, case in cases]
    drifts = [float(case.get("stationarity", {}).get("relative_drift", np.nan)) for _, _, case in cases]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0), constrained_layout=True)

    width = 0.36
    axes[0].barh(y - width / 2.0, bulk_counts, height=width, color="#4d908e", label="Bulk samples")
    axes[0].barh(y + width / 2.0, profile_counts, height=width, color="#2a6fbb", label="Profile snapshots")
    axes[0].axvline(10, color="#4d908e", linestyle="--", linewidth=1.2)
    axes[0].axvline(5, color="#2a6fbb", linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Retained-window sample count [-]")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(loc="lower right")
    axes[0].text(0.02, 0.98, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    axes[1].barh(y, drifts, color=[COLORS[key] for key, _, _ in cases], edgecolor="#1b1b1b", linewidth=1.0)
    axes[1].axvline(0.05, color="#7f0000", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Stationarity drift [-]")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].text(0.02, 0.98, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    for output_dir in output_dirs:
        savefig(fig, output_dir, "stationarity_window_sufficiency.pdf")
    plt.close(fig)


def build_pressure_health_audit(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    labels = [short_tag(label) for _, label, _ in cases]
    y = np.arange(len(cases))
    metrics = [
        (
            "Pressure scale ratio",
            [float(case["pressure_signal"]["mean_pressure_scale_ratio"]) for _, _, case in cases],
            2.5,
        ),
        (
            "Drift / hydrostatic scale",
            [float(case["pressure_signal"]["hydrostatic_drift_ratio"]) for _, _, case in cases],
            5.0,
        ),
        (
            "Raw / detrended RMS",
            [float(case["pressure_signal"]["raw_to_detrended_rms_ratio"]) for _, _, case in cases],
            25.0,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.0), constrained_layout=True)
    for index, (ax, (title, values, limit)) in enumerate(zip(axes, metrics)):
        ax.barh(y, values, color=[COLORS[key] for key, _, _ in cases], edgecolor="#1b1b1b", linewidth=1.0)
        ax.axvline(limit, color="#7f0000", linestyle="--", linewidth=1.2)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        ax.text(0.02, 0.98, f"({chr(ord('a') + index)})", transform=ax.transAxes, va="top", ha="left", fontsize=11, fontweight="bold")
    for output_dir in output_dirs:
        savefig(fig, output_dir, "pressure_health_audit.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
    for axis, profile_key, ylabel in (
        (axes[0], "liquid_velocity_z0p25", "Liquid axial velocity at z = 0.25 m [m/s]"),
        (axes[1], "liquid_velocity_z0p40", "Liquid axial velocity at z = 0.40 m [m/s]"),
    ):
        for index, (key, label, analysis) in enumerate(cases):
            add_profile(
                axis,
                analysis,
                profile_key,
                label,
                COLORS[key],
                ylabel,
                show_reference=index == 0,
            )
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    for output_dir in output_dirs:
        savefig(fig, output_dir, "liquid_velocity_profile_validation.pdf")
    plt.close(fig)


def build_score_figure(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    admissible_cases = [item for item in cases if item[2].get("feasibility_gate", {}).get("admissible", False)]
    screened_cases = [item for item in cases if not item[2].get("feasibility_gate", {}).get("admissible", False)]
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.2), constrained_layout=True, height_ratios=[2.0, 1.0])
    for ax, group, title in (
        (axes[0], admissible_cases, "Admissible candidates"),
        (axes[1], screened_cases, "Screened-out candidates (latent score shown only for context)"),
    ):
        if not group:
            ax.set_axis_off()
            continue
        labels = [short_tag(label) for _, label, _ in group]
        scores = [
            float(analysis["final_ranking_score"]) if analysis.get("feasibility_gate", {}).get("admissible", False) else float(analysis["urcapa_score"])
            for _, _, analysis in group
        ]
        x = np.arange(len(group))
        bars = ax.bar(x, scores, color=[COLORS[key] for key, _, _ in group], edgecolor="#1b1b1b", linewidth=1.0)
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2.0, score + 0.04, f"{score:.2f}", ha="center", va="bottom", fontsize=8)
        if ax is axes[1]:
            for bar in bars:
                bar.set_hatch("///")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Continuity score [-]")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", alpha=0.25)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.set_ylim(0.0, max(scores) * 1.20)
    for output_dir in output_dirs:
        savefig(fig, output_dir, "response_score_comparison.pdf")
        write_json(
            output_dir,
            "response_score_comparison_manifest.json",
            {
                "admissible_tags": [candidate_tag(str(analysis["run_id"])) for _, _, analysis in admissible_cases],
                "screened_tags": [candidate_tag(str(analysis["run_id"])) for _, _, analysis in screened_cases],
                "admissible_run_ids": [str(analysis["run_id"]) for _, _, analysis in admissible_cases],
                "screened_run_ids": [str(analysis["run_id"]) for _, _, analysis in screened_cases],
                "font_policy_min_pt": 9,
            },
        )
    plt.close(fig)


def build_pareto_figure(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    pareto_cases = pareto_plot_cases(cases)
    seen = {str(analysis["run_id"]) for _, _, analysis in pareto_cases}
    processed_dir = ROOT / "results" / "processed"
    for path in [
        processed_dir / "scbit_tpbm_e1_20260312_195516_analysis.json",
        processed_dir / "tomi_tpbm_f1_20260312_223450_analysis.json",
        processed_dir / "tomi_tpbm_f2_20260312_224836_analysis.json",
        *sorted(processed_dir.glob("fclbit_tpbm_g1_*_analysis.json")),
        *sorted(processed_dir.glob("clmcd_tpbm_h1_*_analysis.json")),
        *sorted(processed_dir.glob("clmcd_tpbm_h2_*_analysis.json")),
    ]:
        if not path.exists():
            continue
        analysis = load_analysis(path)
        if analysis is None:
            continue
        run_id = str(analysis["run_id"])
        if run_id in seen or not ranked_direct_case(analysis):
            continue
        pareto_cases.append(("latest_theory", label_from_run_id(run_id), analysis))
        seen.add(run_id)
    pareto_cases = sorted(pareto_cases, key=lambda item: float(item[2]["final_ranking_score"]))
    if not pareto_cases:
        return
    front_ids = set(pareto_front(pareto_cases))
    fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
    bulk_values = np.array(
        [float(analysis["bulk_holdup"]["relative_error"]) for _, _, analysis in pareto_cases],
        dtype=float,
    )
    color_min = float(bulk_values.min())
    color_max = float(bulk_values.max())
    if color_max < color_min:
        raise RuntimeError("Pareto colorbar bounds are inconsistent with the selected bulk-holdup metric.")
    offsets = [(10, 6), (10, -10), (-22, 8), (-18, -12), (10, 10), (-20, 10)]
    scatter = None
    for index, (key, label, analysis) in enumerate(pareto_cases):
        x_value = gas_ipe(analysis)
        y_value = velocity_ipe(analysis)
        bulk_value = float(analysis["bulk_holdup"]["relative_error"])
        run_id = str(analysis["run_id"])
        marker = "D" if run_id in front_ids else "o"
        scatter = ax.scatter(
            x_value,
            y_value,
            s=170 if run_id in front_ids else 150,
            c=[bulk_value],
            cmap="viridis_r",
            vmin=color_min,
            vmax=color_max,
            marker=marker,
            edgecolor="#1b1b1b",
            linewidth=1.4 if run_id in front_ids else 1.0,
        )
        dx, dy = offsets[index % len(offsets)]
        ax.annotate(candidate_tag(run_id), (x_value, y_value), textcoords="offset points", xytext=(dx, dy), fontsize=8)
    ax.set_xlabel("Gas-profile integrated error [-]")
    ax.set_ylabel("Liquid-velocity integrated profile error [-]")
    ax.grid(alpha=0.25)
    if scatter is None:
        raise RuntimeError("Pareto figure failed to create a scatter artist for the selected candidate pool.")
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Bulk-holdup correlation rel. error [-]")
    for output_dir in output_dirs:
        savefig(fig, output_dir, "direct_observable_pareto.pdf")
        write_json(
            output_dir,
            "direct_observable_pareto_manifest.json",
            {
                "candidate_tags": [candidate_tag(str(analysis["run_id"])) for _, _, analysis in pareto_cases],
                "candidate_run_ids": [str(analysis["run_id"]) for _, _, analysis in pareto_cases],
                "pareto_front_tags": [candidate_tag(run_id) for run_id in front_ids],
                "pareto_front_run_ids": sorted(front_ids),
                "x_metric": "gas_profile_integrated_error",
                "y_metric": "liquid_velocity_integrated_error",
                "color_metric": "bulk_holdup_relative_error",
                "color_label": "Bulk-holdup correlation rel. error [-]",
            },
        )
    plt.close(fig)


def build_dynamic_summary(cases: list[tuple[str, str, dict[str, object]]], output_dirs: list[Path]) -> None:
    labels = [label for _, label, _ in cases]
    x = np.arange(len(cases))
    metrics = [
        ("Pressure layer", [0.0 if not case["feasibility_gate"]["pressure_usable"] else float(case["dynamic_observables"]["anchor"]["pressure_uncertainty_scaled_error"]) for _, _, case in cases]),
        ("Freq. mismatch", [float(case["dynamic_observables"]["anchor"]["frequency_consistency_error"]) for _, _, case in cases]),
        ("Struct. risk", [float(case["regime_conditioning"]["structural_risk_penalty"]) for _, _, case in cases]),
        ("Startup maxCo", [float(case["startup_metrics"]["max_courant"]) for _, _, case in cases]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.4), constrained_layout=True)
    for ax, (title, values) in zip(axes.flat, metrics):
        bars = ax.bar(x, values, color=[COLORS[key] for key, _, _ in cases])
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.01 * max(1.0, max(values)), f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    for output_dir in output_dirs:
        savefig(fig, output_dir, "dynamic_observables_summary.pdf")
    plt.close(fig)


def draw_box(ax: plt.Axes, center: tuple[float, float], text: str, width: float, height: float, color: str) -> None:
    x0 = center[0] - width / 2.0
    y0 = center[1] - height / 2.0
    patch = FancyBboxPatch(
        (x0, y0),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.5,
        edgecolor=color,
        facecolor=color,
        alpha=0.18,
    )
    ax.add_patch(patch)
    ax.text(center[0], center[1], text, ha="center", va="center", fontsize=10)


def connect(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color="#3b3b3b")
    ax.add_patch(arrow)


def build_model_ladder(
    option1_path: Path | None,
    species_route_path: Path | None,
    output_dirs: list[Path],
) -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.0), constrained_layout=True)
    ax.set_axis_off()
    ax.text(0.03, 0.93, "Retained admissible ladder", fontsize=11, fontweight="bold", ha="left", va="center")
    ax.text(0.03, 0.58, "Quarantined or non-retained hydrodynamic branches", fontsize=11, fontweight="bold", ha="left", va="center")
    ax.text(0.03, 0.24, "Compatibility and transfer closeout", fontsize=11, fontweight="bold", ha="left", va="center")

    retained_nodes = [
        ((0.12, 0.78), "Baseline\nscreening\nreference", "#0b525b"),
        ((0.28, 0.78), "A4\npoint-calibrated\nTPBM comparator", "#5b8e7d"),
        ((0.44, 0.78), "B1\nretained\nhydrodynamic winner", "#3a7d44"),
        ((0.60, 0.78), "B2 and D1\nadmissible\nalternatives", "#4d908e"),
    ]
    historical_nodes = []
    processed_dir = ROOT / "results" / "processed"
    if any(processed_dir.glob("mgfc_tpbm_m*_analysis.json")):
        historical_nodes.append(((0.12, 0.43), "M1/M2\nPACFFC route\ncurrent-pass test", "#7c5c37"))
    if any(processed_dir.glob("tomi_tpbm_f*_analysis.json")) or any(processed_dir.glob("fclbit_tpbm_g1*_analysis.json")):
        historical_nodes.append(((0.28, 0.43), "F/G\nlocal-force and\nfiltered-BIT negatives", "#b23a48"))
    if any(processed_dir.glob("clmcd_tpbm_h*_analysis.json")):
        historical_nodes.append(((0.44, 0.43), "H1/H2\ndrag-envelope\nnegatives", "#8b5e34"))
    if any(processed_dir.glob("ccibmorph_tpbm_j*_analysis.json")) or any((ROOT / "results" / "novel_methods").glob("ccibmorph*_stop_summary.json")):
        historical_nodes.append(((0.60, 0.43), "J1/J2\nCCIB-Morph\nquarantined", "#c77d36"))
    if any(processed_dir.glob("cafdfilt_tpbm_k*_analysis.json")):
        historical_nodes.append(((0.76, 0.43), "K1/K2\nCAFD-FILT\nquarantined", "#9c6644"))
    if any(processed_dir.glob("rpmc2rp_l*_analysis.json")):
        historical_nodes.append(((0.92, 0.43), "L1/L2\nrepresentative-phase\nquarantined", "#bf4342"))

    option1_verdict = "Option 1\nmorphology route\naudited retired"
    if option1_path and option1_path.exists():
        payload = json.loads(option1_path.read_text())
        if payload.get("feasible", False):
            option1_verdict = "Option 1\nmorphology route\nauditable pilot"
    closeout_label = "DOX-CPL\nnear-coupled\ncontinuation"
    if species_route_path and species_route_path.exists():
        payload = json.loads(species_route_path.read_text())
        closeout_label = f"{payload.get('acronym', 'DOX-CPL')}\nnear-coupled\ncontinuation"

    closeout_nodes = [
        ((0.26, 0.11), option1_verdict, "#6c757d"),
        ((0.54, 0.11), "Direct gate fixed:\nSommer profiles primary,\npressure capped secondary", "#2a6fbb"),
        ((0.82, 0.11), closeout_label, "#b15e3e"),
    ]

    ladder_nodes = []
    for center, label, color in retained_nodes + historical_nodes + closeout_nodes:
        draw_box(ax, center, label, width=0.18, height=0.18, color=color)
        ladder_nodes.append({"label": label.replace("\n", " "), "x": center[0], "y": center[1], "color": color})

    for left, right in zip(retained_nodes[:-1], retained_nodes[1:]):
        connect(ax, (left[0][0] + 0.09, left[0][1]), (right[0][0] - 0.09, right[0][1]))
    connect(ax, (0.44, 0.69), (0.44, 0.52))
    connect(ax, (0.44, 0.34), (0.54, 0.20))
    connect(ax, (0.26, 0.20), (0.45, 0.20))
    connect(ax, (0.63, 0.20), (0.73, 0.20))
    for output_dir in output_dirs:
        savefig(fig, output_dir, "model_ladder.pdf")
        write_json(
            output_dir,
            "model_ladder_manifest.json",
            {
                "font_policy_min_pt": 10,
                "retained_nodes": [item[1].replace("\n", " ") for item in retained_nodes],
                "historical_nodes": [item[1].replace("\n", " ") for item in historical_nodes],
                "closeout_nodes": [item[1].replace("\n", " ") for item in closeout_nodes],
                "contains_option1_closeout": True,
                "contains_transfer_closeout": True,
                "node_count": len(ladder_nodes),
            },
        )
    plt.close(fig)


def build_method_schematic(output_dirs: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.set_axis_off()
    nodes = {
        "prior": (0.12, 0.75, "Distributor-informed\nhyperprior"),
        "rom": (0.35, 0.75, "Physics ROM\nprescreener"),
        "run": (0.58, 0.75, "Sequential thin-3D\nconfirmations"),
        "objective": (0.84, 0.75, "Observable-wise\nlikelihoods + gate"),
        "posterior": (0.35, 0.28, "Screening posterior\nmass + predictive checks"),
        "retain": (0.73, 0.28, "Retain by continuity\nscore; show Pareto tradeoffs"),
    }
    for name, (x, y, text) in nodes.items():
        color = "#b15e3e" if name in {"objective", "retain"} else "#0b525b"
        draw_box(ax, (x, y), text, width=0.20 if name in {"extract", "retain"} else 0.18, height=0.24, color=color)
    connect(ax, (0.21, 0.75), (0.26, 0.75))
    connect(ax, (0.44, 0.75), (0.49, 0.75))
    connect(ax, (0.67, 0.75), (0.74, 0.75))
    connect(ax, (0.58, 0.63), (0.42, 0.38))
    connect(ax, (0.44, 0.28), (0.62, 0.28))
    connect(ax, (0.84, 0.63), (0.76, 0.40))
    for output_dir in output_dirs:
        savefig(fig, output_dir, "urcapa_method_schematic.pdf")
    plt.close(fig)


def build_bayesian_intervals(posterior_path: Path, output_dirs: list[Path]) -> None:
    payload = json.loads(posterior_path.read_text())
    analyses = []
    weights = []
    for item in payload.get("actual_runs", []):
        path = ROOT / item["analysis_path"]
        if not path.exists():
            continue
        analysis = load_analysis(path)
        if not (
            analysis.get("feasibility_gate", {}).get("admissible", False)
            and analysis.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False)
            and analysis.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False)
        ):
            continue
        analyses.append(analysis)
        weights.append(float(item.get("posterior_weight_hint", math.exp(-float(analysis["final_ranking_score"])))))
    if not analyses:
        return
    weights = np.array(weights, dtype=float)
    total_weight = float(weights.sum())
    if total_weight <= 0.0:
        weights = np.full_like(weights, 1.0 / max(len(weights), 1), dtype=float)
    else:
        weights = weights / total_weight
    labels = [candidate_tag(str(a["run_id"])) for a in analyses]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    x = np.arange(len(analyses))
    bars = ax.bar(x, weights, color="#2a6fbb", edgecolor="#1b1b1b", linewidth=1.0)
    for bar, weight in zip(bars, weights):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{weight:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Screening posterior mass [-]")
    ax.set_xlabel("Confirmed candidate")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0.0, max(0.25, 1.15 * float(weights.max())))
    for output_dir in output_dirs:
        savefig(fig, output_dir, "hb_posterior_intervals.pdf")
        write_json(
            output_dir,
            "hb_posterior_intervals_manifest.json",
            {
                "candidate_tags": labels,
                "candidate_run_ids": [str(a["run_id"]) for a in analyses],
                "screening_weights": [float(weight) for weight in weights],
            },
        )
    plt.close(fig)


def build_retention_robustness(robustness_path: Path, output_dirs: list[Path]) -> None:
    payload = json.loads(robustness_path.read_text())
    winner_frequency = payload.get("weight_robustness", {}).get("winner_frequency", {})
    leave_one_out = payload.get("leave_one_observable_out", {})
    if not winner_frequency:
        return

    labels = [candidate_tag(run_id) for run_id in winner_frequency]
    fractions = [float(item["fraction"]) for item in winner_frequency.values()]
    loo_labels = []
    loo_ranks = []
    loo_winners = []
    for key, item in leave_one_out.items():
        loo_labels.append(
            {
                "omit_gas_profile": "Drop gas",
                "omit_liquid_velocity": "Drop vel.",
                "omit_bulk_holdup": "Drop bulk",
                "omit_pressure": "Drop press.",
            }.get(key, key)
        )
        loo_ranks.append(int(item["retained_winner_rank"]))
        loo_winners.append(candidate_tag(str(item["winner_run_id"])))

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    x = np.arange(len(labels))
    axes[0].bar(x, fractions, color="#2a6fbb", edgecolor="#1b1b1b", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Win fraction under weight perturbations [-]")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].text(0.02, 0.98, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    y = np.arange(len(loo_labels))
    axes[1].barh(y, loo_ranks, color="#bc6c25", edgecolor="#1b1b1b", linewidth=1.0)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f"{label} ({winner})" for label, winner in zip(loo_labels, loo_winners)])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Retained-winner rank after leave-one-out [-]")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].text(0.02, 0.98, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    for output_dir in output_dirs:
        savefig(fig, output_dir, "retention_robustness.pdf")
    plt.close(fig)


def build_bulk_bias_decomposition(bulk_bias_path: Path, output_dirs: list[Path]) -> None:
    payload = json.loads(bulk_bias_path.read_text())
    components = payload.get("components", [])
    if not components:
        return
    labels = [item["component"].replace("_", "\n") for item in components]
    y = np.arange(len(components))
    rel = [float(item["delta_relative_error"]) for item in components]
    abs_bias = [1.0e3 * float(item["delta_absolute_bias"]) for item in components]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)
    axes[0].barh(y, rel, color="#bc6c25", edgecolor="#1b1b1b", linewidth=1.0)
    axes[0].axvline(0.0, color="#1b1b1b", linewidth=1.1)
    axes[0].set_xlabel(r"$\Delta$ bulk relative error [-]")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].text(0.02, 0.98, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    axes[1].barh(y, abs_bias, color="#4d908e", edgecolor="#1b1b1b", linewidth=1.0)
    axes[1].axvline(0.0, color="#1b1b1b", linewidth=1.1)
    axes[1].set_xlabel(r"$\Delta$ absolute bias [$10^{-3}$]")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].text(0.02, 0.98, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    for output_dir in output_dirs:
        savefig(fig, output_dir, "bulk_bias_decomposition.pdf")
    plt.close(fig)


def build_gas_profile_coverage(coverage_path: Path, output_dirs: list[Path]) -> None:
    payload = json.loads(coverage_path.read_text())
    cases = [("Retained B1", payload["retained"]), ("K2 comparator", payload["comparison"])]
    metrics = [
        ("Coverage fraction [-]", "coverage_fraction"),
        ("Mean residual [-]", "mean_normalized_residual"),
        ("Integrated excess [-]", "integrated_excess_over_band"),
    ]
    plane_labels = ["z = 0.25 m", "z = 0.40 m"]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), constrained_layout=True)
    colors = ["#3a7d44", "#8b1e3f"]

    for axis, (title, key) in zip(axes, metrics):
        x = np.arange(len(plane_labels))
        width = 0.34
        for idx, (label, case) in enumerate(cases):
            values = [
                float(case["planes"]["gas_holdup_z0p25"][key]),
                float(case["planes"]["gas_holdup_z0p40"][key]),
            ]
            axis.bar(x + (idx - 0.5) * width, values, width=width, label=label, color=colors[idx], edgecolor="#1b1b1b", linewidth=1.0)
        axis.set_xticks(x)
        axis.set_xticklabels(plane_labels)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left")

    for output_dir in output_dirs:
        savefig(fig, output_dir, "gas_profile_coverage.pdf")
    plt.close(fig)


def build_samt_axd_transfer_summary(samt_axd_path: Path, output_dirs: list[Path]) -> None:
    payload = json.loads(samt_axd_path.read_text())
    best_fit = payload["best_fit"]
    old_ref = payload["old_surrogate_reference"]
    new_ref = payload["new_model_reference"]
    uncertainty = payload["uncertainty_bands"]
    hydro_envelope = payload.get("hydrodynamic_envelope")
    sections = best_fit["sections"]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), constrained_layout=True)

    summary_labels = ["Old mean", "Old eff.", "New intr.", "New eff."]
    summary_values = [
        1.0e3 * float(old_ref["screening_mean_kLa_s_inv"]),
        1.0e3 * float(old_ref["effective_kLa_s_inv"]),
        1.0e3 * float(new_ref["intrinsic_kLa_s_inv"]),
        1.0e3 * float(new_ref["effective_kLa_s_inv"]),
    ]
    summary_colors = ["#b8c0c7", "#8fa3b0", "#f4a259", "#d17c0b"]
    if hydro_envelope is not None:
        summary_labels.append("PACFFC eff.")
        summary_values.append(1.0e3 * float(hydro_envelope["challenger_best_fit"]["summary_metrics"]["global_effective_kLa_s_inv"]))
        summary_colors.append("#457b9d")
    axes[0].bar(
        np.arange(len(summary_labels)),
        summary_values,
        color=summary_colors,
        edgecolor="#1b1b1b",
        linewidth=1.0,
    )
    axes[0].set_xticks(np.arange(len(summary_labels)))
    axes[0].set_xticklabels(summary_labels, rotation=20, ha="right")
    axes[0].set_ylabel(r"$k_La$ [$10^{-3}$ s$^{-1}$]")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].text(0.02, 0.98, "(a)", transform=axes[0].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    y_locations = [float(section["y_m"]) for section in sections]
    eff_values = [1.0e3 * float(section["effective_kLa_s_inv"]) for section in sections]
    intr_values = [1.0e3 * float(section["intrinsic_kLa_s_inv"]) for section in sections]
    axes[1].plot(y_locations, intr_values, marker="o", linewidth=2.2, color="#d17c0b", label="Intrinsic")
    axes[1].plot(y_locations, eff_values, marker="s", linewidth=2.2, color="#3a7d44", label="Effective")
    if hydro_envelope is not None:
        hydro_sections = hydro_envelope["sectionwise_effective_kLa_bounds"]
        hydro_y = [float(item["section_name"].split("_y")[-1].replace("p", ".")) for item in hydro_sections]
        hydro_eff = [1.0e3 * float(item["challenger_effective_kLa_s_inv"]) for item in hydro_sections]
        hydro_low = [1.0e3 * float(item["lower_effective_kLa_s_inv"]) for item in hydro_sections]
        hydro_high = [1.0e3 * float(item["upper_effective_kLa_s_inv"]) for item in hydro_sections]
        axes[1].fill_between(hydro_y, hydro_low, hydro_high, color="#457b9d", alpha=0.12, label="Hydro envelope")
        axes[1].plot(hydro_y, hydro_eff, marker="^", linewidth=1.8, color="#457b9d", label="PACFFC eff.")
    axes[1].set_xlabel("Section height y [m]")
    axes[1].set_ylabel(r"$k_La$ [$10^{-3}$ s$^{-1}$]")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right")
    axes[1].text(0.02, 0.98, "(b)", transform=axes[1].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    sensitivity_labels = ["No shape", "No contamination", "No axial disp."]
    sensitivity_values = [
        1.0e3 * float(payload["sensitivity"]["no_shape_effective_kLa_s_inv"]),
        1.0e3 * float(payload["sensitivity"]["no_contamination_effective_kLa_s_inv"]),
        1.0e3 * float(payload["sensitivity"]["no_axial_dispersion_effective_kLa_s_inv"]),
    ]
    sensitivity_colors = ["#7d8597", "#6c757d", "#bc4749"]
    if hydro_envelope is not None:
        sensitivity_labels.append("PACFFC hydro")
        sensitivity_values.append(1.0e3 * float(hydro_envelope["challenger_best_fit"]["summary_metrics"]["global_effective_kLa_s_inv"]))
        sensitivity_colors.append("#457b9d")
    axes[2].bar(
        np.arange(len(sensitivity_labels)),
        sensitivity_values,
        color=sensitivity_colors,
        edgecolor="#1b1b1b",
        linewidth=1.0,
    )
    axes[2].axhline(1.0e3 * float(new_ref["effective_kLa_s_inv"]), color="#3a7d44", linestyle="--", linewidth=1.5, label="Calibrated eff.")
    axes[2].fill_between(
        [-0.5, len(sensitivity_labels) - 0.5],
        1.0e3 * float(uncertainty["global_effective_kLa_s_inv"]["p05"]),
        1.0e3 * float(uncertainty["global_effective_kLa_s_inv"]["p95"]),
        color="#3a7d44",
        alpha=0.12,
        zorder=0,
    )
    if hydro_envelope is not None:
        hydro_bounds = hydro_envelope["envelope_bounds"]["global_effective_kLa_s_inv"]
        axes[2].fill_between(
            [-0.5, len(sensitivity_labels) - 0.5],
            1.0e3 * float(hydro_bounds[0]),
            1.0e3 * float(hydro_bounds[1]),
            color="#457b9d",
            alpha=0.08,
            zorder=0,
        )
    axes[2].set_xticks(np.arange(len(sensitivity_labels)))
    axes[2].set_xticklabels(sensitivity_labels, rotation=18, ha="right")
    axes[2].set_ylabel(r"$k_La^{\mathrm{eff}}$ [$10^{-3}$ s$^{-1}$]")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(loc="upper left")
    axes[2].text(0.02, 0.98, "(c)", transform=axes[2].transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    for output_dir in output_dirs:
        savefig(fig, output_dir, "samt_axd_transfer_summary.pdf")
    plt.close(fig)


def build_dox_cpl_transport_summary(species_route_path: Path, output_dirs: list[Path]) -> None:
    payload = json.loads(species_route_path.read_text())
    inherited = payload["inherited_transfer_basis"]
    prescreener = payload["prescreener"]["best_fit"]
    prescreener_winner = prescreener.get("winner_summary", {})
    confirmation = payload["confirmation"]
    hydro = payload.get("hydrodynamic_envelope", {})
    comparison_path = ROOT / "results" / "summaries" / "hburcapa_tpbm_b1_dox_cpl_vs_samt_axd_and_mgfc.json"
    comparison = json.loads(comparison_path.read_text()) if comparison_path.exists() else {}

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.4), constrained_layout=True)

    labels = ["Old surrogate", "SAMT-AXD", "DOX-CPL", "PACFFC env."]
    values = [
        float(comparison.get("old_surrogate_effective_kLa_s_inv", math.nan)),
        float(inherited["effective_kLa_s_inv"]),
        float(comparison.get("dox_cpl_effective_kLa_s_inv", confirmation["fitted_effective_kLa_s_inv"])),
        float(hydro.get("challenger_confirmation", {}).get("fitted_effective_kLa_s_inv", math.nan)),
    ]
    colors = ["#9aa5b1", "#d17c0b", "#2a6fbb", "#457b9d"]
    axes[0, 0].bar(np.arange(len(labels)), values, color=colors, edgecolor="#1b1b1b", linewidth=1.0)
    axes[0, 0].set_xticks(np.arange(len(labels)))
    axes[0, 0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0, 0].set_ylabel(r"Effective $k_L a$ [s$^{-1}$]")
    axes[0, 0].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[0, 0].grid(axis="y", alpha=0.24)

    time = np.array(confirmation["field_history_time_s"], dtype=float)
    b1_c = np.array(confirmation["field_history_mean_C_O2_mol_per_m3"], dtype=float)
    b1_y = np.array(confirmation["field_history_mean_Y_O2_gas"], dtype=float)
    mgfc_c = np.array(hydro.get("challenger_confirmation", {}).get("field_history_mean_C_O2_mol_per_m3", []), dtype=float)
    mgfc_y = np.array(hydro.get("challenger_confirmation", {}).get("field_history_mean_Y_O2_gas", []), dtype=float)
    axes[0, 1].plot(time, b1_c, color="#2a6fbb", linewidth=2.2, marker="o", label=r"B1 $\langle C_{O_2}\rangle$")
    if mgfc_c.size:
        axes[0, 1].plot(time, mgfc_c, color="#457b9d", linewidth=2.0, marker="s", label=r"PACFFC $\langle C_{O_2}\rangle$")
    axes[0, 1].axhline(float(confirmation["saturation_C_O2_mol_per_m3"]), color="#444444", linestyle="--", linewidth=1.2, label=r"$C^\ast_{O_2}$")
    axes[0, 1].set_xlabel("Frozen-field transport time [s]")
    axes[0, 1].set_ylabel(r"$\langle C_{O_2} \rangle$ [mol m$^{-3}$]")
    axes[0, 1].grid(alpha=0.24)
    twin_top = axes[0, 1].twinx()
    twin_top.plot(time, b1_y, color="#bc4749", linewidth=2.0, marker="^", label=r"B1 $\langle Y_{O_2,g}\rangle$")
    if mgfc_y.size:
        twin_top.plot(time, mgfc_y, color="#8b1e3f", linewidth=1.8, marker="d", label=r"PACFFC $\langle Y_{O_2,g}\rangle$")
    twin_top.set_ylabel(r"$\langle Y_{O_2,g} \rangle$ [-]")
    lines1, labels1 = axes[0, 1].get_legend_handles_labels()
    lines2, labels2 = twin_top.get_legend_handles_labels()
    axes[0, 1].legend(lines1 + lines2, labels1 + labels2, loc="center right")

    sections = confirmation["section_summaries"]
    y_centers = np.array([0.5 * (float(item["y_range_m"][0]) + float(item["y_range_m"][1])) for item in sections], dtype=float)
    intrinsic = np.array([float(item["mean_intrinsic_kLa_s_inv"]) for item in sections], dtype=float)
    concentration = np.array([float(item["mean_final_C_O2_mol_per_m3"]) for item in sections], dtype=float)
    gas_y = np.array([float(item["mean_final_Y_O2_gas"]) for item in sections], dtype=float)
    axes[1, 0].plot(y_centers, intrinsic, color="#bc4749", linewidth=2.2, marker="o", label="Intrinsic section mean")
    axes[1, 0].set_xlabel("Section center y [m]")
    axes[1, 0].set_ylabel(r"Intrinsic $k_L a$ [s$^{-1}$]")
    axes[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[1, 0].grid(alpha=0.24)
    twin = axes[1, 0].twinx()
    twin.plot(y_centers, concentration, color="#3a7d44", linewidth=2.0, marker="s", label=r"Final $\langle C_{O_2}\rangle$")
    twin.plot(y_centers, gas_y, color="#2a6fbb", linewidth=1.8, marker="^", label=r"Final $\langle Y_{O_2,g}\rangle$")
    twin.set_ylabel(r"Final section mean [-] / [mol m$^{-3}$]")
    lines, labels_left = axes[1, 0].get_legend_handles_labels()
    lines2, labels_right = twin.get_legend_handles_labels()
    axes[1, 0].legend(lines + lines2, labels_left + labels_right, loc="lower right")

    summary_labels = ["Presc. ratio", "Confirm ratio", "Mass-balance", "Envelope width"]
    summary_values = [
        float(prescreener_winner.get("fitted_effective_to_intrinsic_ratio", math.nan)),
        float(confirmation["fitted_effective_to_intrinsic_ratio"]),
        float(confirmation["o2_mass_balance_closure_fraction"]),
        float(hydro.get("B1_vs_MGFC_envelope_width", {}).get("effective_kLa_s_inv", math.nan)),
    ]
    axes[1, 1].bar(np.arange(len(summary_labels)), summary_values, color=["#8d99ae", "#2a6fbb", "#3a7d44", "#457b9d"], edgecolor="#1b1b1b", linewidth=1.0)
    axes[1, 1].axhline(0.03, color="#7f0000", linestyle="--", linewidth=1.0)
    axes[1, 1].set_xticks(np.arange(len(summary_labels)))
    axes[1, 1].set_xticklabels(summary_labels, rotation=16, ha="right")
    axes[1, 1].set_ylabel("Ratio / fraction [-]")
    axes[1, 1].grid(axis="y", alpha=0.24)

    for idx, axis in enumerate(axes.flat):
        axis.text(0.02, 0.98, f"({chr(ord('a') + idx)})", transform=axis.transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    manifest = {
        "method_id": payload["method_id"],
        "effective_kLa_s_inv": float(confirmation["fitted_effective_kLa_s_inv"]),
        "mgfc_effective_kLa_s_inv": float(hydro.get("challenger_confirmation", {}).get("fitted_effective_kLa_s_inv", math.nan)),
        "field_summary": confirmation["field_summary"],
    }
    for output_dir in output_dirs:
        savefig(fig, output_dir, "dox_cpl_transport_summary.pdf")
        write_json(output_dir, "dox_cpl_transport_summary_manifest.json", manifest)
    plt.close(fig)


def label_from_run_id(run_id: str) -> str:
    if run_id.startswith("hbspan4_tpbm_n1_"):
        return "Wider thin-3D confirmation"
    if run_id.startswith("rpmc2rp_l1_"):
        return "RPMC-L1"
    if run_id.startswith("rpmc2rp_l2_"):
        return "RPMC-L2"
    if "_a4_" in run_id:
        return "Point-calibrated TPBM"
    if "_b1_" in run_id:
        return "Bias-aware HB winner"
    if "_b2_" in run_id:
        return "Bias-aware HB alternative"
    if "_c1_" in run_id:
        return "Source-aware C1"
    if "_c2_" in run_id:
        return "Source-aware C2"
    if "_e1_" in run_id:
        return "SCBIT continuation"
    if "_d1_" in run_id:
        return "Richer spanwise continuation"
    if "_h1_" in run_id:
        return "Contamination-drag H1"
    if "_h2_" in run_id:
        return "Contamination-drag H2"
    if "_m1_" in run_id:
        return "Pressure-anchored PACFFC"
    if "_m2_" in run_id:
        return "Pressure-anchored PACFFC fallback"
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--improved", required=True)
    parser.add_argument("--seed-winner")
    parser.add_argument("--winner")
    parser.add_argument("--bayes-alt")
    parser.add_argument("--latest-theory")
    parser.add_argument("--fixed-poly")
    parser.add_argument("--quasi3d")
    parser.add_argument("--structural-confirmation")
    parser.add_argument("--sizegroup")
    parser.add_argument("--comparator")
    parser.add_argument("--rdmc")
    parser.add_argument("--posterior")
    parser.add_argument("--robustness")
    parser.add_argument("--bulk-bias")
    parser.add_argument("--gas-coverage")
    parser.add_argument("--validation-honesty")
    parser.add_argument("--samt-axd")
    parser.add_argument("--species-route")
    parser.add_argument("--option1-audit")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-dir")
    args = parser.parse_args()

    cases = case_payloads(args)
    output_dirs = [Path(args.output_dir)]
    if args.report_dir:
        output_dirs.append(Path(args.report_dir))

    main_validation_cases = subset_cases(cases, {"baseline", "seed_winner", "winner", "latest_theory", "scbit_e1"})
    maturity_cases = subset_cases(cases, {"seed_winner", "winner", "hb_b2", "latest_theory", "scbit_e1", "hbdi_c1", "hbdi_c2", "quasi3d", "structural_confirmation", "clmcd_h1", "clmcd_h2"})
    diagnostics_cases = subset_cases(cases, {"winner", "hb_b2", "latest_theory", "scbit_e1", "hbdi_c1", "fixed_poly", "sizegroup", "rdmc", "clmcd_h1", "clmcd_h2"})

    build_history_figure(main_validation_cases or cases, output_dirs)
    build_profile_figures(main_validation_cases or cases, output_dirs)
    build_sommer_direct_overlays(main_validation_cases or cases, output_dirs)
    build_score_figure(cases, output_dirs)
    build_dynamic_summary(cases, output_dirs)
    build_stationarity_and_sufficiency(maturity_cases or cases, output_dirs)
    build_pressure_health_audit(diagnostics_cases or cases, output_dirs)
    build_pareto_figure(cases, output_dirs)
    build_model_ladder(
        Path(args.option1_audit) if args.option1_audit else None,
        Path(args.species_route) if args.species_route else None,
        output_dirs,
    )
    build_method_schematic(output_dirs)
    if args.posterior:
        build_bayesian_intervals(Path(args.posterior), output_dirs)
    if args.robustness:
        build_retention_robustness(Path(args.robustness), output_dirs)
    if args.bulk_bias:
        build_bulk_bias_decomposition(Path(args.bulk_bias), output_dirs)
    if args.gas_coverage:
        build_gas_profile_coverage(Path(args.gas_coverage), output_dirs)
    if args.samt_axd:
        build_samt_axd_transfer_summary(Path(args.samt_axd), output_dirs)
    if args.species_route:
        build_dox_cpl_transport_summary(Path(args.species_route), output_dirs)


if __name__ == "__main__":
    main()
