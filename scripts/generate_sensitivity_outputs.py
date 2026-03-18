#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text())
    data["_source"] = str(path)
    return data


def label_for_run(data: dict[str, object]) -> str:
    source = Path(str(data["_source"])).stem
    if "pipaac" in source:
        return "Retained URCAPA"
    if "improved_ramped" in source:
        return "Improved mono"
    if "baseline_iz_ramped" in source:
        return "Cleaned baseline"
    if "coarse" in source:
        return "Coarse mesh"
    if "fine" in source:
        return "Fine mesh"
    if "dt" in source:
        return "Smaller time step"
    if "avg" in source:
        return f"Window {data['averaging_window_s'][0]:.0f}-{data['averaging_window_s'][1]:.0f} s"
    return "Reference"


def savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")


def fmt(value: float) -> str:
    if abs(value) < 1.0e-3:
        return f"{value:.2e}"
    return f"{value:.4f}"


def ranking_score(case: dict[str, object]) -> float:
    if not case.get("feasibility_gate", {}).get("admissible", True):
        return float(case["urcapa_score"])
    if "final_ranking_score" in case and float(case["final_ranking_score"]) < 1.0e5:
        return float(case["final_ranking_score"])
    return float(case["novel_response_score"])


def score_basis_label(case: dict[str, object]) -> str:
    basis = case.get("score_basis", {})
    if basis.get("directly_comparable_to_retained_ladder", False):
        return "direct"
    return "supp."


def gate_label(case: dict[str, object]) -> str:
    return "pass" if case.get("feasibility_gate", {}).get("admissible", False) else "gated out"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--figure-output", required=True)
    parser.add_argument("--table-output", required=True)
    args = parser.parse_args()

    baseline = load(Path(args.baseline))
    cases = [load(Path(path)) for path in args.cases]

    labels = [label_for_run(case) for case in cases]
    holdup = [float(case["bulk_holdup"]["mean"]) for case in cases]
    score = [ranking_score(case) for case in cases]
    drift = [float(case["statistical_convergence"]["stationarity"]["relative_drift"]) for case in cases]
    startup_maxco = [float(case["startup_metrics"]["max_courant"]) for case in cases]
    basis = [score_basis_label(case) for case in cases]

    x = np.arange(len(cases))
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), constrained_layout=True)
    colors = ["#0b6e4f" if case["run_id"] == baseline["run_id"] else "#b33f62" for case in cases]

    axes[0, 0].bar(x, holdup, color=colors)
    axes[0, 0].axhline(float(baseline["bulk_holdup"]["reference_value"]), color="#333333", linestyle="--", linewidth=1.2)
    axes[0, 0].set_ylabel("Bed gas holdup [-]")

    score_bars = axes[0, 1].bar(x, score, color=colors, edgecolor="#1b1b1b", linewidth=0.8)
    for bar, case in zip(score_bars, cases):
        if not case.get("feasibility_gate", {}).get("admissible", False):
            bar.set_hatch("///")
    axes[0, 1].set_ylabel("Score on each run basis [-]")

    axes[1, 0].bar(x, drift, color=colors)
    axes[1, 0].axhline(0.0, color="#333333", linewidth=1.0)
    axes[1, 0].set_ylabel("Stationarity drift [-]")

    axes[1, 1].bar(x, startup_maxco, color=colors)
    axes[1, 1].axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    axes[1, 1].set_ylabel("Start-up maxCo [-]")

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)

    axes[0, 1].text(
        0.99,
        0.98,
        "direct = retained ladder basis",
        ha="right",
        va="top",
        fontsize=8,
        transform=axes[0, 1].transAxes,
    )
    axes[0, 1].text(
        0.99,
        0.90,
        "supp. = non-comparable supplemental basis",
        ha="right",
        va="top",
        fontsize=8,
        transform=axes[0, 1].transAxes,
    )
    axes[0, 1].text(
        0.99,
        0.82,
        "hatched = gate failed",
        ha="right",
        va="top",
        fontsize=8,
        transform=axes[0, 1].transAxes,
    )
    for idx, tag in enumerate(basis):
        axes[0, 1].text(idx, score[idx] + 0.03 * max(score), tag, ha="center", va="bottom", fontsize=8)

    savefig(fig, Path(args.figure_output))
    plt.close(fig)

    table_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Mesh, time-step, and averaging-window sensitivity checks for the repaired benchmark-aligned workflow. Scores marked supplemental are not directly rank-comparable one-to-one with the retained URCAPA ladder.}",
        "\\label{tab:sensitivity_summary}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        "Case & Cells & $\\Delta t$ [s] & Window [s] & Basis & Gate & $\\bar{\\varepsilon}_g$ & Latent $J$ & Drift & Start-up maxCo \\\\",
        "\\midrule",
    ]
    for label, case in zip(labels, cases):
        cells = case["mesh_cells"]
        window = case["averaging_window_s"]
        table_lines.append(
            f"{label} & {cells[0]}$\\times${cells[1]}$\\times${cells[2]} & "
            f"{case['delta_t_s']:.4f} & {window[0]:.0f}--{window[1]:.0f} & "
            f"{score_basis_label(case)} & {gate_label(case)} & {fmt(case['bulk_holdup']['mean'])} & {fmt(ranking_score(case))} & "
            f"{fmt(case['statistical_convergence']['stationarity']['relative_drift'])} & "
            f"{fmt(case['startup_metrics']['max_courant'])} \\\\"
        )
    table_lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}", ""])
    table_output = Path(args.table_output)
    table_output.parent.mkdir(parents=True, exist_ok=True)
    table_output.write_text("\n".join(table_lines))


if __name__ == "__main__":
    main()
