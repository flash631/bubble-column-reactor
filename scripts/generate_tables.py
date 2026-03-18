#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

import numpy as np


def load(path: Path | None) -> dict[str, object] | None:
    if path is None:
        return None
    return json.loads(path.read_text())


def fmt(value: float) -> str:
    if abs(value) < 1.0e-3 or abs(value) >= 1.0e4:
        return f"{value:.2e}"
    return f"{value:.4f}"


def prose_fmt(value: float, digits: int = 3) -> str:
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-2 or abs(value) >= 1.0e3:
        return f"{value:.{digits}e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{value:.{digits}f}"


def tex_sci(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"\\num{{{value:.{digits}e}}}"


def weighted_quantile(values: list[float], weights: list[float], quantile: float) -> float:
    if not values:
        return math.nan
    array = np.array(values, dtype=float)
    w = np.array(weights, dtype=float)
    order = np.argsort(array)
    array = array[order]
    w = w[order]
    cumulative = np.cumsum(w)
    if cumulative[-1] <= 0.0:
        return float(array[len(array) // 2])
    target = quantile * cumulative[-1]
    return float(array[np.searchsorted(cumulative, target, side="left")])


def ranked_direct_case(case: dict[str, object]) -> bool:
    return (
        bool(case.get("feasibility_gate", {}).get("admissible", False))
        and bool(case.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False))
        and bool(case.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False))
    )


def direct_metric(case: dict[str, object], key: str, fallback_profile_key: str | None = None) -> float:
    direct_metrics = case.get("primary_direct_metrics", {})
    if isinstance(direct_metrics.get(key), (int, float)):
        return float(direct_metrics[key])
    if fallback_profile_key is not None:
        if key.endswith("integrated_error"):
            return float(case["profiles"][fallback_profile_key]["integrated_profile_error"])
        if key.endswith("uncertainty_scaled_error"):
            return float(case["profiles"][fallback_profile_key]["uncertainty_scaled_error"])
    return math.nan


def gas_ipe(case: dict[str, object]) -> float:
    return direct_metric(case, "gas_profile_integrated_error", "gas_holdup_z0p25")


def velocity_ipe(case: dict[str, object]) -> float:
    return direct_metric(case, "liquid_velocity_integrated_error", "liquid_velocity_z0p25")


def gas_uncertainty(case: dict[str, object]) -> float:
    return direct_metric(case, "gas_profile_uncertainty_scaled_error", "gas_holdup_z0p25")


def velocity_uncertainty(case: dict[str, object]) -> float:
    return direct_metric(case, "liquid_velocity_uncertainty_scaled_error", "liquid_velocity_z0p25")


def direct_profile_objective(case: dict[str, object]) -> float:
    if isinstance(case.get("primary_direct_metrics", {}).get("direct_profile_objective"), (int, float)):
        return float(case["primary_direct_metrics"]["direct_profile_objective"])
    return 0.45 * gas_uncertainty(case) + 0.55 * velocity_uncertainty(case)


def decision_flag(case: dict[str, object], key: str, fallback: bool) -> bool:
    logic = case.get("decision_logic", {})
    if key in logic:
        return bool(logic[key])
    return fallback


def pareto_front_rows(cases: list[dict[str, object]]) -> list[dict[str, object]]:
    front: list[dict[str, object]] = []
    for case in cases:
        dominated = any(
            other.get("run_id") != case.get("run_id")
            and gas_ipe(other) <= gas_ipe(case)
            and velocity_ipe(other) <= velocity_ipe(case)
            and (
                gas_ipe(other) < gas_ipe(case)
                or velocity_ipe(other) < velocity_ipe(case)
            )
            for other in cases
        )
        if not dominated:
            front.append(case)
    return front


def pareto_candidate_rows(rows: list[tuple[str, dict[str, object]]]) -> list[dict[str, object]]:
    return [case for _, case in rows if ranked_direct_case(case)]


def case_rows(args: argparse.Namespace) -> list[tuple[str, dict[str, object]]]:
    rows: list[tuple[str, dict[str, object]]] = []
    seen_run_ids: set[str] = set()
    latest_theory = load(Path(args.latest_theory)) if getattr(args, "latest_theory", None) else None
    latest_theory_primary = load(Path(args.latest_theory_primary)) if getattr(args, "latest_theory_primary", None) else None
    latest_theory_fallback = load(Path(args.latest_theory_fallback)) if getattr(args, "latest_theory_fallback", None) else None

    def dynamic_label(data: dict[str, object] | None, fallback: str) -> str:
        if data is None:
            return fallback
        run_id = str(data.get("run_id", ""))
        return posterior_case_label(run_id) if run_id else fallback

    mapping = [
        ("Cleaned baseline", load(Path(args.baseline))),
        ("Legacy mono comparator", load(Path(args.improved))),
        ("Point-calibrated TPBM comparator", load(Path(args.seed_winner)) if getattr(args, "seed_winner", None) else None),
        ("Retained winner", load(Path(args.winner)) if args.winner else None),
        ("Bias-aware HB alternative", load(Path(args.bayes_alt)) if getattr(args, "bayes_alt", None) else None),
        (dynamic_label(latest_theory, "Latest theory"), latest_theory),
        (dynamic_label(latest_theory_primary, "Latest theory primary"), latest_theory_primary),
        (dynamic_label(latest_theory_fallback, "Latest theory fallback"), latest_theory_fallback),
        ("Thin-3D mono comparator", load(Path(args.comparator)) if getattr(args, "comparator", None) else None),
        ("URCAPA-FB-RDMC", load(Path(args.rdmc)) if getattr(args, "rdmc", None) else None),
        ("Static fixed-poly branch", load(Path(args.fixed_poly)) if args.fixed_poly else None),
        ("Richer spanwise continuation", load(Path(args.quasi3d)) if getattr(args, "quasi3d", None) else None),
        ("Wider thin-3D confirmation", load(Path(args.structural_confirmation)) if getattr(args, "structural_confirmation", None) else None),
        ("Static size-group branch", load(Path(args.sizegroup)) if getattr(args, "sizegroup", None) else None),
    ]
    for label, data in mapping:
        if data is not None:
            run_id = str(data.get("run_id", ""))
            if run_id and run_id in seen_run_ids:
                continue
            rows.append((label, data))
            seen_run_ids.add(run_id)
    if getattr(args, "posterior", None):
        posterior = load(Path(args.posterior))
        if posterior is not None:
            for item in posterior.get("actual_runs", []):
                analysis_path = Path(__file__).resolve().parents[1] / str(item.get("analysis_path", ""))
                if not analysis_path.exists():
                    continue
                data = load(analysis_path)
                if data is None:
                    continue
                run_id = str(data.get("run_id", ""))
                if run_id in seen_run_ids:
                    continue
                rows.append((posterior_case_label(run_id), data))
                seen_run_ids.add(run_id)
    return rows


def main_text_rows(rows: list[tuple[str, dict[str, object]]]) -> list[tuple[str, dict[str, object]]]:
    preferred = [
        "Cleaned baseline",
        "Legacy mono comparator",
        "Point-calibrated TPBM comparator",
        "Retained winner",
        "Bias-aware HB alternative",
        "Bias-aware source-informed C1",
        "Richer spanwise continuation",
    ]
    mapping = {label: case for label, case in rows}
    return [(label, mapping[label]) for label in preferred if label in mapping]


def posterior_case_label(run_id: str) -> str:
    if run_id.startswith("mgfc_tpbm_m1_"):
        return "Pressure-anchored PACFFC"
    if run_id.startswith("mgfc_tpbm_m2_"):
        return "Pressure-anchored PACFFC fallback"
    if run_id.startswith("hbspan4_tpbm_n1_"):
        return "Wider thin-3D confirmation"
    if run_id.startswith("rpmc2rp_l1_"):
        return "RPMC-L1"
    if run_id.startswith("rpmc2rp_l2_"):
        return "RPMC-L2"
    if "_c1_" in run_id:
        return "Bias-aware source-informed C1"
    if "_c2_" in run_id:
        return "Bias-aware source-informed C2"
    if "_b2_" in run_id:
        return "Bias-aware HB alternative"
    return run_id


def retained_case(rows: list[tuple[str, dict[str, object]]], winner_path: str | None) -> dict[str, object]:
    if winner_path:
        winner = load(Path(winner_path))
        if winner is None:
            raise RuntimeError(f"Unable to load winner analysis: {winner_path}")
        return winner
    admissible_rows = [
        case
        for _, case in rows
        if case.get("feasibility_gate", {}).get("admissible", False)
        and case.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False)
    ]
    if not admissible_rows:
        raise RuntimeError("No directly comparable admissible cases were provided.")
    sufficient_rows = [
        case
        for case in admissible_rows
        if case.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False)
    ]
    pool = sufficient_rows if sufficient_rows else admissible_rows
    return min(pool, key=lambda case: float(case["final_ranking_score"]))


def bubble_label(case: dict[str, object]) -> str:
    phase_mode = case.get("phase_mode", "monodisperse")
    diameters = case.get("gas_class_diameters_m", [])
    if phase_mode == "monodisperse":
        return f"mono {1000.0 * float(diameters[0]):.2f} mm" if diameters else "mono"
    if phase_mode == "pbm_transport":
        pbm = case.get("population_balance", {})
        group_count = len(pbm.get("size_groups_m", []))
        return f"PBM {group_count} groups"
    if phase_mode == "fixed_poly3":
        return (
            f"poly3 {1000.0 * float(diameters[0]):.1f}/"
            f"{1000.0 * float(diameters[1]):.1f}/"
            f"{1000.0 * float(diameters[2]):.1f} mm"
        )
    return f"poly2 {1000.0 * float(diameters[0]):.1f}/{1000.0 * float(diameters[-1]):.1f} mm"


def compact_case_label(label: str) -> str:
    if label.startswith("mgfc_tpbm_m1_"):
        return "PACFFC"
    if label.startswith("mgfc_tpbm_m2_"):
        return "PACFFC-fallback"
    return {
        "Cleaned baseline": "Baseline",
        "Legacy mono comparator": "Mono comparator",
        "Point-calibrated TPBM comparator": "A4 comparator",
        "Retained winner": "Retained B1",
        "Bias-aware HB alternative": "B2 alternative",
        "Pressure-anchored PACFFC": "PACFFC",
        "Pressure-anchored PACFFC fallback": "PACFFC-fallback",
        "RPMC-L1": "RPMC-L1",
        "RPMC-L2": "RPMC-L2",
        "RPMC-L2 fallback": "RPMC-L2",
        "Bias-aware source-informed C1": "Source C1",
        "Bias-aware source-informed C2": "Source C2",
        "Thin-3D mono comparator": "Mono cmp.",
        "Wider thin-3D confirmation": "Wider thin-3D",
        "URCAPA-FB-RDMC": "FB-RDMC",
        "Static fixed-poly branch": "Fixed-poly",
        "Richer spanwise continuation": "Spanwise cont.",
        "Static size-group branch": "Size-group",
    }.get(label, label)


def compact_route_label(case: dict[str, object]) -> str:
    phase_mode = str(case.get("phase_mode", "monodisperse"))
    diameters = [float(value) for value in case.get("gas_class_diameters_m", [])]
    if phase_mode == "monodisperse" and diameters:
        return f"mono-{1000.0 * diameters[0]:.2f}"
    if phase_mode == "pbm_transport":
        pbm = case.get("population_balance", {})
        return f"TPBM-{len(pbm.get('size_groups_m', []))}"
    if phase_mode == "fixed_poly3":
        return "poly3"
    return "poly2"


def compact_run_label(label: str, case: dict[str, object]) -> str:
    if label.startswith("mgfc_tpbm_m1_"):
        return "M1"
    if label.startswith("mgfc_tpbm_m2_"):
        return "M2"
    mapping = {
        "Cleaned baseline": "baseline",
        "Legacy mono comparator": "mono",
        "Point-calibrated TPBM comparator": "A4",
        "Retained winner": "B1",
        "Bias-aware HB alternative": "B2",
        "Pressure-anchored PACFFC": "M1",
        "Pressure-anchored PACFFC fallback": "M2",
        "Wider thin-3D confirmation": "N1",
        "RPMC-L1": "L1",
        "RPMC-L2": "L2",
        "RPMC-L2 fallback": "L2",
        "Bias-aware source-informed C1": "C1",
        "Bias-aware source-informed C2": "C2",
        "Thin-3D mono comparator": "cmp",
        "URCAPA-FB-RDMC": "RDMC",
        "Static fixed-poly branch": "FP2",
        "Richer spanwise continuation": "Q3D",
        "Static size-group branch": "SG",
    }
    return mapping.get(label, str(case["run_id"]))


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
    if "_b1_" in run_id:
        return "B1"
    if "_b2_" in run_id:
        return "B2"
    if run_id.startswith(("thin3d_", "quasi3d_")):
        return "T3D"
    if run_id.startswith("urcapa_fb_rdmc_"):
        return "RDMC"
    if run_id.startswith("fixedpoly"):
        return "FP2"
    if run_id.startswith("sizegroup"):
        return "SG"
    return run_id


def gate_label(case: dict[str, object]) -> str:
    return "pass" if case.get("feasibility_gate", {}).get("admissible", False) else "inadmissible"


def family_label(case: dict[str, object]) -> str:
    run_id = str(case.get("run_id", ""))
    source_mode = str(case.get("distributor_model", {}).get("source_mode", "collapsed_uniform"))
    if run_id.startswith("mgfc_tpbm_"):
        return "pressure-anchored contamination-aware filtered continuation"
    if run_id.startswith("rpmc2rp_l1_") or run_id.startswith("rpmc2rp_l2_"):
        return "representative-phase morphology-conditioned continuation"
    if run_id.startswith("hbdi_tpbm_"):
        return "bias-aware distributor-informed HB-URCAPA-TPBM"
    if run_id.startswith("hburcapa_tpbm_"):
        return "HB-URCAPA-TPBM comparator"
    if run_id.startswith("scbit_tpbm_"):
        return "shape-/contamination-aware SCBIT continuation"
    if run_id.startswith("tomi_tpbm_"):
        return "classwise Tomiyama interphase-force continuation"
    if run_id.startswith("fclbit_tpbm_"):
        return "filtered local contamination-aware lift/BIT continuation"
    if run_id.startswith("clmcd_tpbm_"):
        return "local contamination- and morphology-conditioned drag continuation"
    if run_id.startswith("ccibmorph_tpbm_"):
        return "CCIB-Morph drag/BIT continuation"
    if run_id.startswith("cafdfilt_tpbm_"):
        return "CAFD-FILT continuation"
    if run_id.startswith("urcapa_tpbm_dap_"):
        return "point-calibrated TPBM comparator"
    if run_id.startswith("pipaac_") or run_id.startswith("improved_"):
        return "monodisperse URCAPA comparator"
    if run_id.startswith("thin3d_") or run_id.startswith("quasi3d_"):
        return "thin-3D structural comparator"
    if run_id.startswith("hbspan3_tpbm_"):
        return "richer spanwise continuation"
    if run_id.startswith("urcapa_fb_rdmc_"):
        return "fixed-bin mobility-corrected branch"
    if run_id.startswith("fixedpoly"):
        return "static fixed-poly branch"
    if run_id.startswith("sizegroup"):
        return "static size-map branch"
    if source_mode == "reduced_multi_source":
        return "distributor-informed TPBM branch"
    if str(case.get("phase_mode", "")) == "fixed_poly3":
        return "static size-map branch"
    return str(case.get("method_label", case.get("phase_mode", "candidate")))


def scientific_verdict(case: dict[str, object], retained_run_id: str) -> str:
    run_id = str(case.get("run_id", ""))
    if run_id == retained_run_id:
        return "retained winner"
    if case.get("circulation_safeguard", {}).get("triggered", False):
        return "retired by circulation safeguard"
    gate = case.get("feasibility_gate", {})
    sufficient = case.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False)
    direct = case.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False)
    predictive_all_pass = case.get("posterior_predictive_checks", {}).get("direct_observables_all_pass")
    failure_reasons = set(gate.get("failure_reasons", []))
    if gate.get("admissible", False) and sufficient and direct:
        if run_id.startswith(("urcapa_tpbm_dap_", "pipaac_", "improved_", "thin3d_", "quasi3d_", "urcapa_fb_rdmc_")):
            return "superseded comparator"
        if run_id.startswith(("scbit_tpbm_", "tomi_tpbm_", "fclbit_tpbm_")):
            return "implemented negative result"
        if run_id.startswith("clmcd_tpbm_"):
            return "implemented negative result"
        if run_id.startswith("ccibmorph_tpbm_"):
            return "implemented negative result"
        if run_id.startswith("cafdfilt_tpbm_"):
            return "implemented negative result"
        if run_id.startswith("hbdi_tpbm_") and predictive_all_pass is False:
            return "admissible but immature"
        return "admissible alternative"
    if gate.get("admissible", False) and not sufficient:
        return "admissible but immature"
    if "pressure_signal_corruption" in failure_reasons:
        return "pressure-gated failure"
    if "workflow_invalid" in failure_reasons or "segmented_schedule_replay" in failure_reasons:
        return "workflow-invalid"
    if not direct and gate.get("admissible", False):
        return "superseded comparator"
    return "inadmissible failure"


def ranked_score_label(case: dict[str, object]) -> str:
    if not case.get("feasibility_gate", {}).get("admissible", False):
        return "gated out"
    return fmt(float(case["final_ranking_score"]))


def final_ablation_label(case: dict[str, object]) -> str:
    if not case.get("feasibility_gate", {}).get("admissible", False):
        return "gated out"
    return fmt(float(case["ablation"]["final_score"]))


def closure_label(name: str) -> str:
    return {
        "IshiiZuber": "IZ",
        "constantCoefficient": "CC",
        "Burns": "Burns",
        "none": "none",
    }.get(name, name)


def tex_escape(text: str) -> str:
    return text.replace("&", "\\&").replace("_", "\\_")


def tex_wrap_text(text: str) -> str:
    return (
        tex_escape(html.unescape(text))
        .replace(";", ";\\allowbreak ")
        .replace("/", "/\\allowbreak ")
        .replace("\\_", "\\_\\allowbreak ")
    )


def taxonomy_model_change(case: dict[str, object], retained_run_id: str) -> str:
    run_id = str(case.get("run_id", ""))
    if run_id.startswith("baseline_"):
        return "cleaned baseline reference"
    if run_id.startswith("pipaac_"):
        return "legacy monodisperse comparator"
    if run_id == retained_run_id:
        return "retained HB-URCAPA-TPBM B1 reference state"
    if "_a4_" in run_id:
        return "point-calibrated TPBM comparator"
    if "_b2_" in run_id:
        return "bias-aware HB alternative"
    if "_c1_" in run_id:
        return "source-informed continuation"
    if "_m1_" in run_id:
        return "morphology-gated filtered hydrodynamic challenger"
    if "_m2_" in run_id:
        return "morphology-gated filtered fallback"
    if "_d1_" in run_id:
        return "richer spanwise structural continuation"
    return family_label(case)


def scientific_verdict_phrase(case: dict[str, object], retained_run_id: str) -> str:
    verdict = scientific_verdict(case, retained_run_id)
    return {
        "retained winner": "retained despite raw Pareto absence",
        "superseded comparator": "historical comparator only",
        "admissible alternative": "admissible but non-retained",
        "admissible but immature": "admissible but still weaker",
        "implemented negative result": "scientific negative result",
        "inadmissible failure": "screened scientific negative",
        "pressure-gated failure": "pressure-screened negative",
        "retired by circulation safeguard": "retired by circulation safeguard",
    }.get(verdict, verdict)


def family_short_label(case: dict[str, object]) -> str:
    run_id = str(case.get("run_id", ""))
    if run_id.startswith("mgfc_tpbm_"):
        return "PACFFC continuation"
    if run_id.startswith("rpmc2rp_l1_") or run_id.startswith("rpmc2rp_l2_"):
        return "RPMC continuation"
    if run_id.startswith("baseline_"):
        return "cleaned baseline"
    if run_id.startswith("hbdi_tpbm_"):
        return "source-informed HB"
    if run_id.startswith("hburcapa_tpbm_"):
        return "HB comparator"
    if run_id.startswith("scbit_tpbm_"):
        return "SCBIT continuation"
    if run_id.startswith("tomi_tpbm_"):
        return "Tomiyama continuation"
    if run_id.startswith("fclbit_tpbm_"):
        return "local contamination-aware continuation"
    if run_id.startswith("clmcd_tpbm_"):
        return "contamination-drag continuation"
    if run_id.startswith("ccibmorph_tpbm_"):
        return "CCIB-Morph continuation"
    if run_id.startswith("cafdfilt_tpbm_"):
        return "CAFD-FILT continuation"
    if run_id.startswith("urcapa_tpbm_dap_"):
        return "TPBM comparator"
    if run_id.startswith("pipaac_") or run_id.startswith("improved_"):
        return "mono comparator"
    if run_id.startswith("thin3d_") or run_id.startswith("quasi3d_"):
        return "thin-3D comparator"
    if run_id.startswith("hbspan3_tpbm_"):
        return "spanwise continuation"
    if run_id.startswith("urcapa_fb_rdmc_"):
        return "mobility branch"
    if run_id.startswith("fixedpoly"):
        return "fixed-poly branch"
    if run_id.startswith("sizegroup"):
        return "size-map branch"
    return str(case.get("method_label", case.get("phase_mode", "candidate")))


def family_summary_cell(case: dict[str, object]) -> str:
    label = family_short_label(case)
    linebreak_map = {
        "PACFFC continuation": "PACFFC\\\\continuation",
        "RPMC continuation": "RPMC\\\\continuation",
        "cleaned baseline": "cleaned\\\\baseline",
        "mono comparator": "mono\\\\comparator",
        "TPBM comparator": "TPBM\\\\comparator",
        "HB comparator": "HB\\\\comparator",
        "SCBIT continuation": "SCBIT\\\\continuation",
        "Tomiyama continuation": "Tomiyama\\\\continuation",
        "local contamination-aware continuation": "local contamination\\\\continuation",
        "contamination-drag continuation": "contamination drag\\\\continuation",
        "CCIB-Morph continuation": "CCIB-Morph\\\\continuation",
        "thin-3D comparator": "thin-3D\\\\comparator",
        "spanwise continuation": "spanwise\\\\continuation",
        "source-informed HB": "source-informed\\\\HB",
        "mobility branch": "mobility\\\\branch",
        "fixed-poly branch": "fixed-poly\\\\branch",
        "size-map branch": "size-map\\\\branch",
    }
    stacked = linebreak_map.get(label)
    if stacked is None:
        return tex_wrap_text(label)
    return f"\\shortstack[l]{{{stacked}}}"


def operational_stop_rows(project_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted((project_root / "results" / "novel_methods").glob("*_stop_summary.json")):
        payload = load(path)
        if payload is not None:
            rows.append(payload)
    return rows


def stop_family_label(payload: dict[str, object]) -> str:
    run_id = str(payload.get("run_id", ""))
    if run_id.startswith("rpmc2rp_l1_") or run_id.startswith("rpmc2rp_l2_"):
        return "RPMC continuation"
    if run_id.startswith("ccibmorph_tpbm_"):
        return "CCIB-Morph continuation"
    if run_id.startswith("cafdfilt_tpbm_"):
        return "CAFD-FILT continuation"
    return tex_escape(str(payload.get("variant", "operational stop")))


def verdict_short_label(verdict: str) -> str:
    return {
        "retained winner": "retained",
        "retired by circulation safeguard": "safeguard retire",
        "implemented negative result": "negative result",
        "superseded comparator": "reference comparator",
        "admissible alternative": "alternative",
        "admissible but immature": "tradeoff branch",
        "inadmissible failure": "screened out",
        "pressure-gated failure": "screened out",
        "workflow-invalid": "workflow-invalid",
    }.get(verdict, verdict)


def is_research_literature_row(row: dict[str, str]) -> bool:
    source_type = str(row.get("source_type", "")).lower()
    if any(token in source_type for token in ("official documentation", "official release note", "repository readme")):
        return False
    if "dataset" in source_type:
        return False
    return any(
        token in source_type
        for token in (
            "journal",
            "conference",
            "accepted manuscript",
            "repository full-text",
            "hybrid journal article",
        )
    )


def literature_citation_label(row: dict[str, str]) -> str:
    authors = [item.strip() for item in str(row.get("authors", "")).split(";") if item.strip()]
    year = str(row.get("year", "")).strip()
    if not authors:
        return f"{str(row.get('title', '')).strip()} ({year})".strip()
    surnames = []
    for author in authors:
        parts = [item.strip() for item in author.split(",") if item.strip()]
        surnames.append(parts[0] if parts else author)
    if len(surnames) == 1:
        author_label = surnames[0]
    elif len(surnames) == 2:
        author_label = f"{surnames[0]} and {surnames[1]}"
    else:
        author_label = f"{surnames[0]} et al."
    return f"{author_label} ({year})" if year else author_label


def literature_provenance(row: dict[str, str]) -> str:
    source_type = str(row.get("source_type", "")).strip()
    license_name = str(row.get("license", "")).strip()
    artifact_kind = str(row.get("artifact_kind", "")).strip()
    parts = [part for part in (source_type, license_name, artifact_kind) if part]
    return "; ".join(parts) or "open-access PDF"


def literature_adoption_note(row: dict[str, str]) -> str:
    title = str(row.get("title", ""))
    actionability = str(row.get("direct_actionability", ""))
    adoption = str(row.get("adoption_status", "")).strip().lower()
    if adoption == "comparator-only":
        return "Comparator-only source kept for context or correlation anchoring; not used as direct retention evidence."
    if adoption == "considered-but-not-adopted":
        if "Reactive Bubble Columns" in title:
            return "Considered only as a future coupled-scalar route; not adopted because the hydrodynamic branch is not yet strong enough."
        return "Considered during the refresh, but not adopted into the retained workflow."
    if "Rectangular Bubble Column" in title:
        return "Adopted for benchmark mapping and retained observable definitions."
    if "Upper Boundary Treatments" in title:
        return "Adopted for outlet treatment and retained-window discipline."
    if "Bayesian Calibration of Bubble Size Dynamics" in title:
        return "Adopted for surrogate-assisted discrepancy-aware calibration logic."
    if "Reduced-Order Model" in title:
        return "Adopted for prescreening and low-cost candidate elimination."
    if "Some aspects on CFD modelling of a homogeneous bubble column regarding the effects of surfactants" in title:
        return "Adopted to bound contamination-aware aspect-ratio, drag, and BIT-dissipation continuation terms."
    if "Revisiting RANS Turbulence Modelling for Bubble-Induced Turbulence" in title:
        return "Used to justify bounded contamination-conditioned BIT updates and to cap surfactant-sensitive BIT claims."
    if "Interfacial Vorticity" in title:
        return "Used to bound the clean and contaminated drag envelopes and to avoid arbitrary mobility factors."
    if "filtering approach for applying the two-fluid model" in title.lower():
        return "Used for the morphology-route feasibility audit and fine-grid caution only; not implemented directly in the retained solver path."
    if "Statistical Analysis of Bubble Parameters" in title:
        return "Adopted for stationarity and sample-sufficiency rules."
    if "Wall Pressure Fluctuations" in title:
        return "Adopted only as a secondary health layer because no direct benchmark trace exists here."
    if "Bubble Shape on Mass Transfer" in title:
        return "Adopted only in postprocessing form; fully coupled scalar transport was not introduced."
    if "Mass Transfer Ratio" in title or "Updated Review on the Available Methods for Measurement and Prediction of the Mass Transfer Coefficients in Bubble Columns" in title:
        return "Used to bound the mass-transfer interpretation and to avoid overclaiming reactor predictivity."
    if "Geometric Properties" in title or "Gas Sparger" in title:
        return "Used to bound distributor-conditioned priors; not treated as direct evidence for retention."
    return actionability or "Used as supporting context only."


def score_basis_label(case: dict[str, object]) -> str:
    basis = case.get("score_basis", {})
    if basis.get("directly_comparable_to_retained_ladder", False):
        return "experimental direct"
    return "supplemental"


def spanwise_mode_label(case: dict[str, object]) -> str:
    spanwise_mode = case.get("spanwise_mode")
    if spanwise_mode:
        return str(spanwise_mode)
    cells = case.get("mesh_cells", [0, 0, 1])
    if len(cells) >= 3 and int(cells[2]) > 1:
        return "quasi3d"
    return "quasi2d"


def bubble_representation(case: dict[str, object]) -> str:
    phase_mode = str(case.get("phase_mode", "monodisperse"))
    diameters = [float(value) for value in case.get("gas_class_diameters_m", [])]
    if phase_mode == "pbm_transport":
        pbm = case.get("population_balance", {})
        groups = [float(value) for value in pbm.get("size_groups_m", [])]
        formatted = "/".join(f"{1000.0 * value:.2f}" for value in groups)
        return f"transport PBM groups {formatted} mm"
    if phase_mode == "monodisperse" and diameters:
        return f"monodisperse active diameter {1000.0 * diameters[0]:.2f} mm"
    if diameters:
        formatted = "/".join(f"{1000.0 * value:.2f}" for value in diameters)
        return f"transported fixed bins {formatted} mm"
    return phase_mode


def best_legacy_mono_case(rows: list[tuple[str, dict[str, object]]]) -> dict[str, object]:
    admissible_mono = [
        case
        for _, case in rows
        if case.get("phase_mode") == "monodisperse"
        and case.get("feasibility_gate", {}).get("admissible", False)
        and case.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False)
    ]
    if not admissible_mono:
        raise RuntimeError("No admissible directly comparable monodisperse reference case was provided.")
    return min(admissible_mono, key=lambda case: float(case["final_ranking_score"]))


def prior_tpbm_case(seed_winner_path: str | None) -> dict[str, object] | None:
    if not seed_winner_path:
        return None
    return load(Path(seed_winner_path))


def write_generated_values(
    output_dir: Path,
    retained: dict[str, object],
    legacy_mono: dict[str, object],
    prior_tpbm: dict[str, object] | None,
    latest_theory: dict[str, object] | None,
    latest_theory_primary: dict[str, object] | None,
    latest_theory_fallback: dict[str, object] | None,
    species_route: dict[str, object] | None,
) -> None:
    def score_macro(case: dict[str, object]) -> str:
        if not case.get("feasibility_gate", {}).get("admissible", False):
            return "gated out"
        return prose_fmt(float(case["final_ranking_score"]))

    sections = list(retained["mass_transfer"]["section_outputs"].values())
    mean_d32_mm = 1000.0 * float(np.mean([section["d32_m"] for section in sections])) if sections else math.nan
    emulator = retained["mass_transfer"].get("two_phase_axial_dispersion_emulator", {})
    generated = [
        f"\\newcommand{{\\RetainedWinnerScore}}{{{prose_fmt(float(retained['final_ranking_score']))}}}",
        f"\\newcommand{{\\RetainedWinnerBulkMean}}{{{prose_fmt(float(retained['bulk_holdup']['mean']))}}}",
        f"\\newcommand{{\\RetainedWinnerBulkRelativeError}}{{{prose_fmt(float(retained['bulk_holdup']['relative_error']))}}}",
        f"\\newcommand{{\\RetainedWinnerGasIPE}}{{{prose_fmt(gas_ipe(retained))}}}",
        f"\\newcommand{{\\RetainedWinnerVelocityIPE}}{{{prose_fmt(velocity_ipe(retained))}}}",
        f"\\newcommand{{\\RetainedWinnerBulkSamples}}{{{int(retained['time_window_samples']['bulk_holdup_samples'])}}}",
        f"\\newcommand{{\\RetainedWinnerProfileSnapshots}}{{{int(retained['time_window_samples']['profile_snapshots'])}}}",
        f"\\newcommand{{\\RetainedWinnerMassTransferHigbieMean}}{{{prose_fmt(float(retained['mass_transfer']['global_screening_values']['higbie_mean_kLa_s_inv']))}}}",
        f"\\newcommand{{\\RetainedWinnerMassTransferFroesslingMean}}{{{prose_fmt(float(retained['mass_transfer']['global_screening_values']['froessling_mean_kLa_s_inv']))}}}",
        f"\\newcommand{{\\RetainedWinnerMassTransferDispersionHigbie}}{{{prose_fmt(float(retained['mass_transfer']['global_screening_values']['dispersion_corrected_higbie_kLa_s_inv']))}}}",
        f"\\newcommand{{\\RetainedWinnerMassTransferDispersionFroessling}}{{{prose_fmt(float(retained['mass_transfer']['global_screening_values']['dispersion_corrected_froessling_kLa_s_inv']))}}}",
        f"\\newcommand{{\\RetainedWinnerTwoPhaseKLa}}{{{prose_fmt(float(retained['mass_transfer']['global_screening_values']['two_phase_effective_kLa_s_inv']))}}}",
        f"\\newcommand{{\\RetainedWinnerLiquidUptakeFraction}}{{{prose_fmt(float(emulator.get('liquid_uptake_fraction', math.nan)))}}}",
        f"\\newcommand{{\\RetainedWinnerGasDepletionFraction}}{{{prose_fmt(float(emulator.get('gas_depletion_fraction', math.nan)))}}}",
        f"\\newcommand{{\\RetainedWinnerMeanDThirtyTwoMm}}{{{prose_fmt(mean_d32_mm, digits=2)}}}",
        f"\\newcommand{{\\LegacyMonoScore}}{{{prose_fmt(float(legacy_mono['final_ranking_score']))}}}",
        f"\\newcommand{{\\LegacyMonoBulkRelativeError}}{{{prose_fmt(float(legacy_mono['bulk_holdup']['relative_error']))}}}",
        f"\\newcommand{{\\LegacyMonoVelocityIPE}}{{{prose_fmt(velocity_ipe(legacy_mono))}}}",
    ]
    if prior_tpbm is not None:
        generated.extend(
            [
                f"\\newcommand{{\\PrePassWinnerScore}}{{{prose_fmt(float(prior_tpbm['final_ranking_score']))}}}",
                f"\\newcommand{{\\PrePassWinnerBulkRelativeError}}{{{prose_fmt(float(prior_tpbm['bulk_holdup']['relative_error']))}}}",
                f"\\newcommand{{\\PrePassWinnerGasIPE}}{{{prose_fmt(gas_ipe(prior_tpbm))}}}",
                f"\\newcommand{{\\PrePassWinnerVelocityIPE}}{{{prose_fmt(velocity_ipe(prior_tpbm))}}}",
            ]
        )
    if latest_theory is not None:
        generated.extend(
            [
                f"\\newcommand{{\\LatestTheoryScore}}{{{score_macro(latest_theory)}}}",
                f"\\newcommand{{\\LatestTheoryBulkRelativeError}}{{{prose_fmt(float(latest_theory['bulk_holdup']['relative_error']))}}}",
                f"\\newcommand{{\\LatestTheoryGasIPE}}{{{prose_fmt(gas_ipe(latest_theory))}}}",
                f"\\newcommand{{\\LatestTheoryVelocityIPE}}{{{prose_fmt(velocity_ipe(latest_theory))}}}",
                f"\\newcommand{{\\LatestTheoryBulkSamples}}{{{int(latest_theory['time_window_samples']['bulk_holdup_samples'])}}}",
                f"\\newcommand{{\\LatestTheoryProfileSnapshots}}{{{int(latest_theory['time_window_samples']['profile_snapshots'])}}}",
            ]
        )
    if latest_theory_primary is not None:
        generated.extend(
            [
                f"\\newcommand{{\\LatestTheoryPrimaryScore}}{{{score_macro(latest_theory_primary)}}}",
                f"\\newcommand{{\\LatestTheoryPrimaryBulkRelativeError}}{{{prose_fmt(float(latest_theory_primary['bulk_holdup']['relative_error']))}}}",
                f"\\newcommand{{\\LatestTheoryPrimaryGasIPE}}{{{prose_fmt(gas_ipe(latest_theory_primary))}}}",
                f"\\newcommand{{\\LatestTheoryPrimaryVelocityIPE}}{{{prose_fmt(velocity_ipe(latest_theory_primary))}}}",
            ]
        )
    if latest_theory_fallback is not None:
        generated.extend(
            [
                f"\\newcommand{{\\LatestTheoryFallbackScore}}{{{score_macro(latest_theory_fallback)}}}",
                f"\\newcommand{{\\LatestTheoryFallbackBulkRelativeError}}{{{prose_fmt(float(latest_theory_fallback['bulk_holdup']['relative_error']))}}}",
                f"\\newcommand{{\\LatestTheoryFallbackGasIPE}}{{{prose_fmt(gas_ipe(latest_theory_fallback))}}}",
                f"\\newcommand{{\\LatestTheoryFallbackVelocityIPE}}{{{prose_fmt(velocity_ipe(latest_theory_fallback))}}}",
            ]
        )
    if species_route is not None:
        confirmation = species_route["confirmation"]
        hydro = species_route.get("hydrodynamic_envelope", {})
        hydro_confirmation = hydro.get("challenger_confirmation", {})
        generated.extend(
            [
                f"\\newcommand{{\\DOXCPLMethodName}}{{{tex_escape(str(species_route.get('acronym', 'DOX-CPL')))}}}",
                f"\\newcommand{{\\DOXCPLEffectiveKLa}}{{{prose_fmt(float(confirmation['fitted_effective_kLa_s_inv']))}}}",
                f"\\newcommand{{\\DOXCPLIntrinsicKLa}}{{{prose_fmt(float(confirmation['mean_intrinsic_kLa_s_inv']))}}}",
                f"\\newcommand{{\\DOXCPLEffectiveToIntrinsic}}{{{prose_fmt(float(confirmation['fitted_effective_to_intrinsic_ratio']))}}}",
                f"\\newcommand{{\\DOXCPLTerminalUptake}}{{{prose_fmt(float(confirmation['mean_terminal_uptake_fraction']))}}}",
                f"\\newcommand{{\\DOXCPLFieldMean}}{{{prose_fmt(float(confirmation['field_summary']['final_mean_C_O2_mol_per_m3']))}}}",
                f"\\newcommand{{\\DOXCPLFieldPFive}}{{{prose_fmt(float(confirmation['field_summary']['final_p05_C_O2_mol_per_m3']))}}}",
                f"\\newcommand{{\\DOXCPLFieldPNinetyFive}}{{{prose_fmt(float(confirmation['field_summary']['final_p95_C_O2_mol_per_m3']))}}}",
                f"\\newcommand{{\\DOXCPLGasMean}}{{{prose_fmt(float(confirmation['field_summary']['final_mean_Y_O2_gas']))}}}",
                f"\\newcommand{{\\DOXCPLMassBalanceClosure}}{{{prose_fmt(float(confirmation['o2_mass_balance_closure_fraction']))}}}",
                f"\\newcommand{{\\DOXCPLMGFCEffectiveKLa}}{{{prose_fmt(float(hydro_confirmation.get('fitted_effective_kLa_s_inv', math.nan)))}}}",
                f"\\newcommand{{\\DOXCPLMGFCTerminalUptake}}{{{prose_fmt(float(hydro_confirmation.get('mean_terminal_uptake_fraction', math.nan)))}}}",
            ]
        )
    generated_path = output_dir.parent / "sections" / "generated_values.tex"
    generated_path.write_text("\n".join(generated) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--improved", required=True)
    parser.add_argument("--winner")
    parser.add_argument("--seed-winner")
    parser.add_argument("--bayes-alt")
    parser.add_argument("--latest-theory")
    parser.add_argument("--latest-theory-primary")
    parser.add_argument("--latest-theory-fallback")
    parser.add_argument("--fixed-poly")
    parser.add_argument("--quasi3d")
    parser.add_argument("--structural-confirmation")
    parser.add_argument("--sizegroup")
    parser.add_argument("--comparator")
    parser.add_argument("--rdmc")
    parser.add_argument("--prescreener")
    parser.add_argument("--posterior")
    parser.add_argument("--stopping")
    parser.add_argument("--robustness")
    parser.add_argument("--option1-audit")
    parser.add_argument("--bulk-bias")
    parser.add_argument("--gas-coverage")
    parser.add_argument("--validation-honesty")
    parser.add_argument("--samt-axd")
    parser.add_argument("--species-route")
    parser.add_argument("--species-audit")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    rows = case_rows(args)
    if not rows:
        raise RuntimeError("At least one analysis file is required.")
    summary_rows = main_text_rows(rows)
    retained = retained_case(rows, args.winner)
    legacy_mono = best_legacy_mono_case(rows)
    prior_tpbm = prior_tpbm_case(getattr(args, "seed_winner", None))
    latest_theory = load(Path(args.latest_theory)) if args.latest_theory else None
    latest_theory_primary = load(Path(args.latest_theory_primary)) if args.latest_theory_primary else None
    latest_theory_fallback = load(Path(args.latest_theory_fallback)) if args.latest_theory_fallback else None
    option1_audit = load(Path(args.option1_audit)) if args.option1_audit else None
    bulk_bias = load(Path(args.bulk_bias)) if args.bulk_bias else None
    gas_coverage = load(Path(args.gas_coverage)) if args.gas_coverage else None
    validation_honesty = load(Path(args.validation_honesty)) if args.validation_honesty else None
    samt_axd = load(Path(args.samt_axd)) if args.samt_axd else None
    species_route = load(Path(args.species_route)) if args.species_route else None
    species_audit = load(Path(args.species_audit)) if args.species_audit else None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Concise validation summary for the retained ladder. $G_{\\mathrm{adm}}$ denotes admissibility, $S_{\\mathrm{suff}}$ sample sufficiency, and $D_{\\mathrm{cmp}}$ direct comparability on the experimental local-profile basis. The appendix contains the full uncertainty-scaled audit table.}",
        "\\label{tab:validation_summary}",
        "\\scriptsize",
        "\\begingroup",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}>{\\raggedright\\arraybackslash}Xccccccc@{}}",
        "\\toprule",
        "Case & Family & $G_{\\mathrm{adm}}/S_{\\mathrm{suff}}/D_{\\mathrm{cmp}}$ & Samples & Bulk rel. err. & Gas IPE & Velocity IPE & Score \\\\",
        "\\midrule",
    ]
    for label, case in summary_rows:
        logic_label = (
            f"{'1' if decision_flag(case, 'G_adm', case.get('feasibility_gate', {}).get('admissible', False)) else '0'}/"
            f"{'1' if decision_flag(case, 'S_suff', case.get('window_sufficiency', {}).get('sufficient_for_ranked_direct_comparison', False)) else '0'}/"
            f"{'1' if decision_flag(case, 'D_cmp', case.get('score_basis', {}).get('directly_comparable_to_retained_ladder', False)) else '0'}"
        )
        validation_table.append(
            f"{compact_case_label(label)} & {family_summary_cell(case)} & {logic_label} & "
            f"{int(case['time_window_samples']['bulk_holdup_samples'])}/{int(case['time_window_samples']['profile_snapshots'])} & "
            f"{fmt(case['bulk_holdup']['relative_error'])} & "
            f"{fmt(gas_ipe(case))} & "
            f"{fmt(velocity_ipe(case))} & "
            f"{ranked_score_label(case)} \\\\"
        )
    validation_table.extend(["\\bottomrule", "\\end{tabularx}", "\\endgroup", "\\end{table}", ""])
    (output_dir / "validation_summary.tex").write_text("\n".join(validation_table))

    provenance_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Explicit benchmark provenance classes used in the retained workflow. The primary direct ranking basis is experimental only; the CFD comparator and correlation anchor remain visible but are not presented as experimental validation.}",
        "\\label{tab:benchmark_provenance}",
        "\\footnotesize",
        "\\begin{tabularx}{\\textwidth}{@{}p{0.20\\textwidth}p{0.18\\textwidth}p{0.22\\textwidth}X@{}}",
        "\\toprule",
        "Observable layer & Class & Source & Notes \\\\",
        "\\midrule",
        "Gas-holdup profiles at $z=\\SI{0.25}{m}$ and $z=\\SI{0.40}{m}$ & experimental benchmark & Sommer et al. RODARE T1 dataset & Open experimental local void-fraction profiles; this is the primary direct ranking basis. \\\\",
        "Liquid-velocity profiles at $z=\\SI{0.25}{m}$ and $z=\\SI{0.40}{m}$ & experimental benchmark & Sommer et al. RODARE T1 dataset & Open experimental local axial-velocity profiles with pointwise uncertainty; this is the primary direct ranking basis. \\\\",
        "Bulk liquid-bed gas holdup & correlation & Ganguli et al. (2026) Eq.~24 & Evaluated from the published low-velocity correlation at $U_g = \\SI{0.002}{m/s}$ with a \\SI{200}{\\micro\\meter} distributor; reported as a secondary scalar anchor only. \\\\",
        "Rectangular-column profiles at $z=\\SI{0.25}{m}$ & literature CFD comparator & Ganguli et al. (2026) & Digitized from a CFD paper and retained as comparator-only context, not experimental validation. \\\\",
        "Low-frequency wall pressure & secondary anchor & Kumar and Ranade (2026) & Used only as a capped secondary hydrodynamic anchor because no benchmark wall-pressure trace exists for the retained operating point. \\\\",
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    (output_dir / "benchmark_provenance.tex").write_text("\n".join(provenance_table))

    taxonomy_rows = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Case-taxonomy crosswalk used in the paper. Hydrodynamic rows are listed separately from the promoted dissolved-species route so the report does not blur frozen-field transport with winner selection.}",
        "\\label{tab:case_taxonomy_crosswalk}",
        "\\footnotesize",
        "\\begin{tabularx}{\\textwidth}{@{}l>{\\raggedright\\arraybackslash}p{0.37\\textwidth}ccX@{}}",
        "\\toprule",
        "Tag & Physical or model change & Admissible & Ranked & Scientific verdict \\\\",
        "\\midrule",
    ]
    taxonomy_candidates = []
    for label, case in rows:
        tag = candidate_tag(str(case["run_id"]))
        if tag in {"Base", "M3", "A4", "B1", "B2", "C1", "D1", "M1"}:
            taxonomy_candidates.append((tag, label, case))
    seen_taxonomy: set[str] = set()
    for tag, label, case in taxonomy_candidates:
        if tag in seen_taxonomy:
            continue
        seen_taxonomy.add(tag)
        taxonomy_rows.append(
            f"{tag} & {tex_wrap_text(taxonomy_model_change(case, str(retained['run_id'])))} & "
            f"{'yes' if case.get('feasibility_gate', {}).get('admissible', False) else 'no'} & "
            f"{'yes' if ranked_direct_case(case) else 'no'} & "
            f"{tex_wrap_text(scientific_verdict_phrase(case, str(retained['run_id'])))} \\\\"
        )
    if species_route is not None:
        taxonomy_rows.extend(
            [
                "\\midrule",
                f"DOX-CPL & {tex_wrap_text('near-coupled dissolved-oxygen transport on frozen B1 hydrodynamics with gas-side oxygen depletion, PBM-derived interfacial area, dynamic Sherwood closure, and dual axial-dispersion transport')} & n/a & no & {tex_wrap_text('implemented but non-improving continuation')} \\\\",
            ]
        )
    taxonomy_rows.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
    (output_dir / "case_taxonomy_crosswalk.tex").write_text("\n".join(taxonomy_rows))

    write_generated_values(
        output_dir,
        retained,
        legacy_mono,
        prior_tpbm,
        latest_theory,
        latest_theory_primary,
        latest_theory_fallback,
        species_route,
    )
    if species_route is not None:
        confirmation = species_route["confirmation"]
        inherited = species_route["inherited_transfer_basis"]
        hydro = species_route.get("hydrodynamic_envelope", {})
        species_comparison_path = Path(__file__).resolve().parents[1] / "results" / "summaries" / "hburcapa_tpbm_b1_dox_cpl_vs_samt_axd_and_mgfc.json"
        species_comparison = load(species_comparison_path) if species_comparison_path.exists() else None
        mass_transfer_table = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Sectionwise summary of the adopted \\texttt{HB-URCAPA-TPBM-DOX-CPL} route on retained B1. The method is a near-coupled dissolved-oxygen transport solve on frozen hydrodynamics with gas-side oxygen depletion, PBM-derived size moments, dynamic Sherwood closure, bounded shape and contamination corrections, and dual gas/liquid axial-dispersion transport.}",
            "\\label{tab:mass_transfer}",
            "\\footnotesize",
            "\\begingroup",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabularx}{\\textwidth}{@{}lccccc>{\\raggedright\\arraybackslash}X@{}}",
            "\\toprule",
            "Sec. & $y$ range [m] & $\\langle \\varepsilon_g \\rangle$ [-] & $\\langle k_L a \\rangle_{\\mathrm{intr}}$ [s$^{-1}$] & $\\langle D_{ax,l} \\rangle$ [m$^2$ s$^{-1}$] & $\\langle C_{O_2} \\rangle_{300\\,s}$ [mol m$^{-3}$] & Notes \\\\",
            "\\midrule",
        ]
        for section in confirmation["section_summaries"]:
            y0, y1 = [float(value) for value in section["y_range_m"]]
            note = {
                1: "Bottom section remains inlet-controlled, with the largest gas-side oxygen reserve and the strongest coupled source driving.",
                2: "Middle section carries the transition from inlet-rich gas to depleted gas while keeping liquid uptake monotone.",
                3: "Upper section shows the smallest remaining gas-side oxygen fraction and the highest final liquid oxygen level.",
            }.get(int(section["section_id"]), "Sectionwise near-coupled oxygen-transfer summary.")
            mass_transfer_table.append(
                f"{int(section['section_id'])} & "
                f"{tex_sci(y0, digits=2)}--{tex_sci(y1, digits=2)} & "
                f"{fmt(float(section['mean_alpha_g']))} & "
                f"{tex_sci(float(section['mean_intrinsic_kLa_s_inv']))} & "
                f"{tex_sci(float(section['mean_liquid_axial_dispersion_m2_per_s']))} & "
                f"{fmt(float(section['mean_final_C_O2_mol_per_m3']))} & "
                f"{tex_wrap_text(note)} \\\\"
            )
        field_summary = confirmation["field_summary"]
        mass_transfer_table.extend(
            [
                "\\midrule",
                f"\\multicolumn{{6}}{{l}}{{Inherited SAMT-AXD effective $k_L a$}} & {tex_sci(float(inherited['effective_kLa_s_inv']))} \\\\",
                f"\\multicolumn{{6}}{{l}}{{DOX-CPL intrinsic / effective $k_L a$}} & {tex_sci(float(confirmation['mean_intrinsic_kLa_s_inv']))} / {tex_sci(float(confirmation['fitted_effective_kLa_s_inv']))} \\\\",
                f"\\multicolumn{{6}}{{l}}{{DOX-CPL effective-to-intrinsic ratio}} & {fmt(float(confirmation['fitted_effective_to_intrinsic_ratio']))} \\\\",
                f"\\multicolumn{{6}}{{l}}{{Final field mean / p05 / p95 $C_{{O_2}}$}} & {fmt(float(field_summary['final_mean_C_O2_mol_per_m3']))} / {fmt(float(field_summary['final_p05_C_O2_mol_per_m3']))} / {fmt(float(field_summary['final_p95_C_O2_mol_per_m3']))} \\\\",
                f"\\multicolumn{{6}}{{l}}{{Final mean $Y_{{O_2,g}}$ / mass-balance closure}} & {fmt(float(field_summary['final_mean_Y_O2_gas']))} / {fmt(float(confirmation['o2_mass_balance_closure_fraction']))} \\\\",
                f"\\multicolumn{{6}}{{l}}{{Terminal uptake fraction}} & {fmt(float(confirmation['mean_terminal_uptake_fraction']))} \\\\",
            ]
        )
        if species_comparison is not None:
            mass_transfer_table.extend(
                [
                    f"\\multicolumn{{6}}{{l}}{{Legacy surrogate effective $k_L a$}} & {tex_sci(float(species_comparison['old_surrogate_effective_kLa_s_inv']))} \\\\",
                    f"\\multicolumn{{6}}{{l}}{{Gain vs. legacy / SAMT-AXD effective $k_L a$}} & {tex_sci(float(species_comparison['effective_kLa_gain_vs_old_surrogate']))} / {tex_sci(float(species_comparison['effective_kLa_gain_vs_samt_axd_effective']))} \\\\",
                ]
            )
        if hydro:
            hydro_confirmation = hydro.get("challenger_confirmation", {})
            envelope = hydro.get("effective_kLa_envelope_s_inv", [math.nan, math.nan])
            mass_transfer_table.extend(
                [
                    f"\\multicolumn{{6}}{{l}}{{PACFFC challenger effective $k_L a$}} & {tex_sci(float(hydro_confirmation.get('fitted_effective_kLa_s_inv', math.nan)))} \\\\",
                    f"\\multicolumn{{6}}{{l}}{{Hydrodynamic envelope width}} & {tex_sci(float(envelope[1]) - float(envelope[0])) if all(math.isfinite(float(v)) for v in envelope) else 'n/a'} \\\\",
                ]
            )
        parameter_text = ", ".join(
            f"{key.replace('_', ' ')}={fmt(float(value))}"
            for key, value in confirmation["parameters"].items()
        )
        mass_transfer_table.extend(
            [
                f"\\multicolumn{{7}}{{p{{0.94\\textwidth}}}}{{Calibration and status: the near-coupled DOX-CPL confirmation introduces only three new free parameters ({tex_wrap_text(parameter_text)}). Shape and contamination bounds are inherited from the SAMT-AXD precursor, while the PACFFC case is carried only as a hydrodynamic uncertainty envelope.}} \\\\",
                "\\bottomrule",
                "\\end{tabularx}",
                "\\endgroup",
                "\\end{table}",
                "",
            ]
        )
    elif samt_axd is not None:
        best_fit = samt_axd["best_fit"]
        global_old = samt_axd["old_surrogate_reference"]
        global_new = samt_axd["new_model_reference"]
        bands = samt_axd["uncertainty_bands"]
        hydro_envelope = samt_axd.get("hydrodynamic_envelope")
        mass_transfer_table = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Sectionwise summary of the adopted \\texttt{HB-URCAPA-TPBM-SAMT-AXD} extension on retained B1. The table uses retained PBM-group fractions, bounded shape and contamination envelopes, sectionwise gas/liquid axial-dispersion coefficients, and the same-benchmark PACFFC hydrodynamic envelope when available. It remains a postprocessed extension rather than a coupled scalar CFD result.}",
            "\\label{tab:mass_transfer}",
            "\\footnotesize",
            "\\begingroup",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabularx}{\\textwidth}{@{}lcccccccc>{\\raggedright\\arraybackslash}X@{}}",
            "\\toprule",
            "Sec. & $\\varepsilon_g$ [-] & small/large [-] & $d_{32,\\ell}$ [mm] & $S_\\phi$ [-] & $M_c$ [-] & $Pe_l$ [-] & $Pe_g$ [-] & $k_La^{\\mathrm{eff}}$ [$10^{-3}$ s$^{-1}$] & Notes \\\\",
            "\\midrule",
        ]
        for section in best_fit["sections"]:
            section_label = f"y={float(section['y_m']):.2f}"
            split = section["representative_phase_split"]
            mass_transfer_table.append(
                f"{section_label} & {fmt(section['gas_holdup'])} & "
                f"{fmt(float(split['small_share']))}/{fmt(float(split['large_share']))} & "
                f"{fmt(1000.0 * float(section['large_phase']['diameter_m']))} & "
                f"{fmt(float(section['large_phase']['shape_multiplier']))} & "
                f"{fmt(float(section['large_phase']['contamination_multiplier']))} & "
                f"{fmt(float(section['liquid_axial_peclet_number']))} & "
                f"{fmt(float(section['gas_axial_peclet_number']))} & "
                f"{fmt(1.0e3 * float(section['effective_kLa_s_inv']))} & "
                f"{tex_wrap_text('near-sparger dispersion is strongest low in the column; effective transfer stays far below the intrinsic value')} \\\\"
            )
        anchors = "; ".join(f"{item['label']} [{item['target_band'][0]:.2f}, {item['target_band'][1]:.2f}]" for item in samt_axd["literature_anchors"])
        mass_transfer_table.extend(
            [
                "\\midrule",
                f"\\multicolumn{{9}}{{l}}{{Legacy surrogate mean / effective}} & {fmt(1.0e3 * float(global_old['screening_mean_kLa_s_inv']))} / {fmt(1.0e3 * float(global_old['effective_kLa_s_inv']))} \\\\",
                f"\\multicolumn{{9}}{{l}}{{SAMT-AXD intrinsic / effective}} & {fmt(1.0e3 * float(global_new['intrinsic_kLa_s_inv']))} / {fmt(1.0e3 * float(global_new['effective_kLa_s_inv']))} \\\\",
                f"\\multicolumn{{9}}{{l}}{{Effective-to-intrinsic ratio}} & {fmt(float(global_new['effective_to_intrinsic_ratio']))} with 5--95\\% band {fmt(float(bands['effective_to_intrinsic_ratio']['p05']))}--{fmt(float(bands['effective_to_intrinsic_ratio']['p95']))} \\\\",
                f"\\multicolumn{{9}}{{l}}{{Liquid uptake / gas depletion}} & {fmt(float(global_new['liquid_uptake_fraction']))} / {fmt(float(global_new['gas_depletion_fraction']))} \\\\",
                f"\\multicolumn{{9}}{{l}}{{Mean large-phase shape / contamination multipliers}} & {fmt(float(global_new['mean_large_shape_multiplier']))} / {fmt(float(global_new['mean_large_contamination_multiplier']))} \\\\",
                f"\\multicolumn{{9}}{{l}}{{Near-sparger/top liquid-dispersion ratio}} & {fmt(float(global_new['near_sparger_to_top_liquid_dispersion_ratio']))} with 5--95\\% band {fmt(float(bands['near_sparger_to_top_liquid_dispersion_ratio']['p05']))}--{fmt(float(bands['near_sparger_to_top_liquid_dispersion_ratio']['p95']))} \\\\",
            ]
        )
        if hydro_envelope is not None:
            challenger_metrics = hydro_envelope["same_basis_10_15_hydrodynamics"]
            effective_bounds = hydro_envelope["envelope_bounds"]["global_effective_kLa_s_inv"]
            mass_transfer_table.extend(
                [
                    f"\\multicolumn{{9}}{{l}}{{PACFFC challenger effective $k_La$}} & {fmt(1.0e3 * float(hydro_envelope['challenger_best_fit']['summary_metrics']['global_effective_kLa_s_inv']))} with envelope {fmt(1.0e3 * float(effective_bounds[0]))}--{fmt(1.0e3 * float(effective_bounds[1]))} \\\\",
                    f"\\multicolumn{{9}}{{l}}{{PACFFC same-basis hydro score / gas / velocity}} & {fmt(float(challenger_metrics['final_ranking_score']))} / {fmt(float(challenger_metrics['gas_ipe']))} / {fmt(float(challenger_metrics['velocity_ipe']))} \\\\",
                ]
            )
        mass_transfer_table.extend(
            [
                f"\\multicolumn{{10}}{{p{{0.94\\textwidth}}}}{{Calibration and literature anchors: shape gain {fmt(float(best_fit['parameters']['shape_gain']))}, contamination gain {fmt(float(best_fit['parameters']['contamination_gain']))}, sparger-dispersion gain {fmt(float(best_fit['parameters']['sparger_dispersion_gain']))}. Anchors used in the calibration audit: {tex_wrap_text(anchors)}.}} \\\\",
                "\\bottomrule",
                "\\end{tabularx}",
                "\\endgroup",
                "\\end{table}",
                "",
            ]
        )
    else:
        section_outputs = retained["mass_transfer"]["section_outputs"]
        mass_transfer_table = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Two-phase axial-dispersion emulator conditioned on the retained hydrodynamics. This table is explicitly postprocessed and non-fully-coupled: it emulates gas-side depletion and liquid-side uptake trends from the retained PBM hydrodynamics rather than claiming coupled scalar CFD.}",
            "\\label{tab:mass_transfer}",
            "\\footnotesize",
            "\\begingroup",
            "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabularx}{\\textwidth}{@{}lccccccc>{\\raggedright\\arraybackslash}X@{}}",
            "\\toprule",
            "Sec. & $\\varepsilon_g$ [-] & $d_{32}$ [mm] & $a_i$ [m$^2$\\,m$^{-3}$] & $u_{\\mathrm{slip}}$ [m\\,s$^{-1}$] & $Pe_l$ [-] & $Pe_g$ [-] & $\\bar{k}_La^{\\mathrm{screen}}$ [$10^{-3}$ s$^{-1}$] & Notes \\\\",
            "\\midrule",
        ]
        for section_name, values in section_outputs.items():
            section_key = section_name.split("_")[-1]
            section_label = f"y={section_key[1:].replace('p', '.')}" if section_key.startswith("y") else section_key
            liquid_pe = (
                abs(float(values["liquid_velocity_m_per_s"])) * float(retained["geometry_m"]["height"])
                / max(float(values["liquid_axial_dispersion_m2_per_s"]), 1.0e-9)
            )
            gas_pe = (
                abs(float(values["gas_velocity_m_per_s"])) * float(retained["geometry_m"]["height"])
                / max(float(values["gas_axial_dispersion_m2_per_s"]), 1.0e-9)
            )
            mass_transfer_table.append(
                f"{section_label} & {fmt(values['gas_holdup'])} & {fmt(1000.0 * float(values['d32_m']))} & "
                f"{fmt(values['interfacial_area_m2_per_m3'])} & {fmt(values['slip_velocity_m_per_s'])} & "
                f"{fmt(liquid_pe)} & {fmt(gas_pe)} & {fmt(1.0e3 * float(values['screening_mean_kLa_s_inv']))} & "
                f"{tex_wrap_text('near-uniform d32; axial trend led by holdup and slip')} \\\\"
            )
        global_values = retained["mass_transfer"]["global_screening_values"]
        emulator = retained["mass_transfer"].get("two_phase_axial_dispersion_emulator", {})
        mass_transfer_table.extend(
            [
                "\\midrule",
                f"\\multicolumn{{8}}{{l}}{{Sectional arithmetic mean}} & $\\bar{{k}}_La^{{screen}}={fmt(1.0e3 * float(global_values['screening_mean_kLa_s_inv']))}\\times 10^{{-3}}$ s$^{{-1}}$ \\\\",
                f"\\multicolumn{{8}}{{l}}{{Two-phase emulator effective mean}} & $k_La^{{eff}}={fmt(1.0e3 * float(global_values['two_phase_effective_kLa_s_inv']))}\\times 10^{{-3}}$ s$^{{-1}}$ \\\\",
                f"\\multicolumn{{8}}{{l}}{{Screening uptake / depletion}} & liquid uptake {fmt(float(emulator.get('liquid_uptake_fraction', math.nan)))}; gas depletion {fmt(float(emulator.get('gas_depletion_fraction', math.nan)))} \\\\",
                f"\\multicolumn{{9}}{{p{{0.94\\textwidth}}}}{{Averaging rule: {tex_wrap_text(retained['mass_transfer']['averaging_rule'].rstrip('.'))}.}} \\\\",
                "\\bottomrule",
                "\\end{tabularx}",
                "\\endgroup",
                "\\end{table}",
                "",
            ]
        )
    (output_dir / "mass_transfer_summary.tex").write_text("\n".join(mass_transfer_table))

    if species_audit is not None:
        audit_rows = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Hard species-route consistency audit. The table separates the precursor, the retained positive one-way continuation, and the near-coupled DOX-CPL branch so definition mismatch, repaired bugs, and remaining numerical weakness stay explicit.}",
            "\\label{tab:species_consistency_audit}",
            "\\footnotesize",
            "\\begingroup",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabularx}{\\textwidth}{@{}lcccc>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X@{}}",
            "\\toprule",
            "Route & $k_La^{intr}$ [s$^{-1}$] & $k_La^{eff}_{audit}$ [s$^{-1}$] & curve-fit $k_La$ [s$^{-1}$] & Closure [-] & Effective-definition note & Audit reading \\\\",
            "\\midrule",
        ]
        for label in ("SAMT-AXD", "DOSET-1W", "DOX-CPL"):
            route = species_audit["routes"][label]
            curve_fit = route.get("curve_fit_effective_kLa_s_inv")
            closure = route.get("mass_balance_closure_fraction")
            audit_rows.append(
                f"{label} & "
                f"{tex_sci(float(route['intrinsic_kLa_s_inv']))} & "
                f"{tex_sci(float(route['audited_effective_kLa_s_inv']))} & "
                f"{tex_sci(float(curve_fit)) if curve_fit is not None else 'n/a'} & "
                f"{fmt(float(closure)) if closure is not None else 'n/a'} & "
                f"{tex_wrap_text(str(route['effective_definition']))} & "
                f"{tex_wrap_text(str(route['hard_reading']))} \\\\"
            )
        audit_rows.extend(
            [
                "\\midrule",
                f"\\multicolumn{{7}}{{p{{0.94\\textwidth}}}}{{Cross-route note: {tex_wrap_text(str(species_audit['cross_route_comparability']['reason']))}}} \\\\",
                "\\bottomrule",
                "\\end{tabularx}",
                "\\endgroup",
                "\\end{table}",
                "",
            ]
        )
        (output_dir / "species_consistency_audit.tex").write_text("\n".join(audit_rows))

    if bulk_bias is not None:
        bias_rows = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Machine-readable decomposition of the retained B1 bulk-holdup bias. The components are empirical finite-difference contrasts rather than orthogonal causal attributions, so the table is used to expose which directions were checked rather than to claim additive closure separation.}",
            "\\label{tab:bulk_bias_decomposition}",
            "\\footnotesize",
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.20\\textwidth}ccccX@{}}",
            "\\toprule",
            "Component & Ref. tag & Test tag & $\\Delta E_{\\varepsilon}$ [-] & $\\Delta b_{\\varepsilon}$ [-] & Reading \\\\",
            "\\midrule",
        ]
        for item in bulk_bias["components"]:
            bias_rows.append(
                f"{tex_wrap_text(item['component'].replace('_', ' '))} & "
                f"{candidate_tag(str(item['reference_run_id']))} & "
                f"{candidate_tag(str(item['comparison_run_id']))} & "
                f"{fmt(float(item['delta_relative_error']))} & "
                f"{fmt(float(item['delta_absolute_bias']))} & "
                f"{tex_wrap_text(str(item['interpretation']))} \\\\"
            )
        retained_metrics = bulk_bias["retained_bulk_metrics"]
        bias_rows.extend(
            [
                "\\midrule",
                f"\\multicolumn{{5}}{{l}}{{Retained B1 bulk mean / reference}} & {fmt(float(retained_metrics['mean']))} / {fmt(float(retained_metrics['reference']))} \\\\",
                f"\\multicolumn{{5}}{{l}}{{Retained absolute bias / relative error}} & {fmt(float(retained_metrics['absolute_bias']))} / {fmt(float(retained_metrics['relative_error']))} \\\\",
                "\\bottomrule",
                "\\end{tabularx}",
                "\\end{table}",
                "",
            ]
        )
        (output_dir / "bulk_bias_decomposition.tex").write_text("\n".join(bias_rows))

    if gas_coverage is not None:
        coverage_rows = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Pointwise gas-profile coverage audit. B1 remains the retained hydrodynamic winner by the audited continuity score, but its gas-holdup coverage is poor and that weakness stays visible here instead of being hidden behind aggregate score terms.}",
            "\\label{tab:gas_profile_coverage}",
            "\\footnotesize",
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.18\\textwidth}cccc>{\\raggedright\\arraybackslash}X@{}}",
            "\\toprule",
            "Case / plane & Coverage [-] & Mean residual [-] & RMS residual [-] & Integrated excess [-] & Reading \\\\",
            "\\midrule",
        ]
        for family_key, family_label in (("retained", "Retained B1"), ("comparison", "K2 comparator")):
            family = gas_coverage[family_key]
            for plane_key, plane in family["planes"].items():
                coverage_rows.append(
                    f"{family_label}, {tex_wrap_text(plane['plane_label'])} & "
                    f"{fmt(float(plane['coverage_fraction']))} & "
                    f"{fmt(float(plane['mean_normalized_residual']))} & "
                    f"{fmt(float(plane['rms_normalized_residual']))} & "
                    f"{fmt(float(plane['integrated_excess_over_band']))} & "
                    f"{tex_wrap_text('coverage absent' if family_key == 'retained' else 'improved only in aggregate')} \\\\"
                )
            aggregate = family["aggregate"]
            coverage_rows.append(
                f"{family_label}, aggregate & "
                f"{fmt(float(aggregate['mean_plane_coverage_fraction']))} & "
                f"{fmt(float(aggregate['mean_plane_normalized_residual']))} & "
                f"--- & {fmt(float(aggregate['mean_plane_integrated_excess']))} & "
                f"{tex_wrap_text('coverage absent in both planes' if family_key == 'retained' else 'lower integrated error only')} \\\\"
            )
        coverage_rows.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
        (output_dir / "gas_profile_coverage.tex").write_text("\n".join(coverage_rows))

    if validation_honesty is not None:
        gas_agg = validation_honesty["gas_holdup_profile"]["aggregate"]
        vel_agg = validation_honesty["liquid_velocity_profile"]["aggregate"]
        ranked_window = validation_honesty["ranked_window"]
        confirmation_window = validation_honesty["confirmation_window"]
        honesty_rows = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Forensic validation-honesty audit for retained B1. The table is intentionally explicit about pointwise weakness: gas coverage remains absent on both audited planes, while the liquid-velocity family is materially stronger only in sign structure and aggregate error.}",
            "\\label{tab:validation_honesty}",
            "\\footnotesize",
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.28\\textwidth}ccccX@{}}",
            "\\toprule",
            "Metric block & Coverage [-] & MAE & RMSE & IPE & Reading \\\\",
            "\\midrule",
            f"Gas holdup, aggregate & {fmt(float(gas_agg['pointwise_coverage_fraction']))} & {fmt(float(gas_agg['MAE']))} & {fmt(float(gas_agg['RMSE']))} & {fmt(float(gas_agg['integrated_profile_error']))} & {tex_wrap_text('No pointwise in-band gas-profile validation is achieved on the retained ranked window.')} \\\\",
            f"Liquid velocity, aggregate & {fmt(float(vel_agg['pointwise_coverage_fraction']))} & {fmt(float(vel_agg['MAE']))} & {fmt(float(vel_agg['RMSE']))} & {fmt(float(vel_agg['integrated_profile_error']))} & {tex_wrap_text('Velocity agreement is materially stronger than gas holdup, but still not uniformly pointwise accurate.')} \\\\",
            f"Velocity sign audit & {fmt(float(vel_agg['sign_agreement_fraction']))} & --- & --- & {fmt(float(vel_agg['centerline_sign_consistency_fraction']))} & {tex_wrap_text('Liquid recirculation sign structure is mostly correct, including the centerline trend on the audited planes.')} \\\\",
            "\\midrule",
            f"Ranked window {ranked_window['window_s'][0]:.0f}--{ranked_window['window_s'][1]:.0f} s & --- & --- & {fmt(float(ranked_window['stationarity']['relative_drift']))} & --- & {tex_wrap_text('Sample-sufficient and rankable on the retained gate.')} \\\\",
            f"Confirmation window {confirmation_window['window_s'][0]:.0f}--{confirmation_window['window_s'][1]:.0f} s & --- & --- & {fmt(float(confirmation_window['stationarity']['relative_drift']))} & --- & {tex_wrap_text('Useful as a stationarity check, but not sample-sufficient for a rigorous new ranking claim.')} \\\\",
            "\\bottomrule",
            "\\end{tabularx}",
            "\\end{table}",
            "",
        ]
        (output_dir / "validation_honesty.tex").write_text("\n".join(honesty_rows))

    if option1_audit is not None:
        blockers = " ".join(str(item) for item in option1_audit.get("blockers", []))
        decision_basis = option1_audit.get("decision_basis", {})
        option1_rows = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Compatibility audit for Option 1, the true morphology-adaptive or multifield pilot. The route was inspected before the transfer-side fallback was adopted, and it was retired for this pass because the current local stack does not expose an auditable same-benchmark pilot path.}",
            "\\label{tab:option1_feasibility}",
            "\\footnotesize",
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.26\\textwidth}cX@{}}",
            "\\toprule",
            "Audit item & Status & Evidence \\\\",
            "\\midrule",
            f"Public grouped or morphology-adaptive theory exists & {'yes' if decision_basis.get('public_theory_exists', True) else 'no'} & {tex_wrap_text('The theory family is public in the refreshed literature corpus and is not retired on scientific-availability grounds.')} \\\\",
            f"Local HZDR morphology code base present & {'yes' if option1_audit['solver_capabilities_summary']['local_hzdr_code_base_present'] else 'no'} & {tex_wrap_text('No local HZDR code base is present on the current stack.')} \\\\",
            f"Same-geometry morphology case listed in inspected repository & {'yes' if option1_audit['hzdr_repository_audit']['same_geometry_morphology_case_listed'] else 'no'} & {tex_wrap_text('The inspected HZDR repository snapshot lists the Sommer benchmark only as a baseline case, not as a same-benchmark morphology-adaptive pilot.')} \\\\",
            f"Same-benchmark mapping clean & {'yes' if decision_basis.get('same_benchmark_mapping_clean', False) else 'no'} & {tex_wrap_text('The current public and local assets do not yet expose a clean same-benchmark morphology-adaptive mapping for this rectangular Sommer case.')} \\\\",
            f"Locally auditable without stack change & {'yes' if decision_basis.get('locally_auditable_without_stack_change', False) else 'no'} & {tex_wrap_text('Retirement in this pass is caused by local auditability and mapping limits, not by a claim that the theory is unavailable in general.')} \\\\",
            f"Decision & {tex_wrap_text(str(option1_audit['decision']).replace('_', ' '))} & {tex_wrap_text(blockers)} \\\\",
            "\\bottomrule",
            "\\end{tabularx}",
            "\\end{table}",
            "",
        ]
        (output_dir / "option1_feasibility.tex").write_text("\n".join(option1_rows))

    dynamic_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Secondary dynamic descriptors for the directly comparable admissible ladder. Pressure remains secondary and capped because no direct benchmark trace exists at the retained operating point.}",
        "\\label{tab:dynamic_summary}",
        "\\small",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Case & Hydrodyn. RMS & $f_p$ [Hz] & Corr. penalty & Symmetry error & Health \\\\",
        "\\midrule",
    ]
    for label, case in rows:
        if not case.get("feasibility_gate", {}).get("admissible", False):
            continue
        dynamic_table.append(
            f"{tex_escape(label)} & {fmt(case['dynamic_observables']['pressure_mid_mean']['hydrodynamic_band_rms'])} & "
            f"{fmt(case['dynamic_observables']['pressure_mid_mean']['hydrodynamic_dominant_frequency_hz'])} & "
            f"{fmt(case['dynamic_observables']['anchor']['pressure_plume_correlation_penalty'])} & "
            f"{fmt(case['dynamic_observables']['anchor']['pressure_symmetry_error'])} & "
            f"{'pass' if case['dynamic_observables']['anchor']['pressure_signal_health']['valid'] else 'quarantined'} \\\\"
        )
    dynamic_table.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (output_dir / "dynamic_summary.tex").write_text("\n".join(dynamic_table))

    ablation_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Transparent ablation of the ranking workflow for the directly comparable admissible candidates. Experimental local profiles enter first, the bulk-holdup correlation remains capped secondary, and pressure stays capped secondary as well.}",
        "\\label{tab:ablation_summary}",
        "\\small",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Case & Direct only & +Bulk corr. & +Pressure & +Quality & +Conditioning & Final \\\\",
        "\\midrule",
    ]
    for label, case in rows:
        if not case.get("feasibility_gate", {}).get("admissible", False):
            continue
        ablation = case["ablation"]
        ablation_table.append(
            f"{tex_escape(label)} & {fmt(ablation['plus_uncertainty_scaling'])} & "
            f"{fmt(ablation.get('plus_bulk_secondary_layer', 0.0))} & "
            f"{fmt(ablation['plus_pressure_secondary_layer'])} & {fmt(ablation['plus_quality_penalties'])} & "
            f"{fmt(ablation['plus_conditioning'])} & {final_ablation_label(case)} \\\\"
        )
    ablation_table.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (output_dir / "ablation_summary.tex").write_text("\n".join(ablation_table))

    comparison_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Main-text run comparison for the retained evidence chain. Full run identifiers are moved to the appendix audit table.}",
        "\\label{tab:run_comparison_summary}",
        "\\footnotesize",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.20\\textwidth}ccccc>{\\raggedright\\arraybackslash}X@{}}",
        "\\toprule",
        "Case & Basis & Window [s] & Samples & Drift & Score & Role in the paper \\\\",
        "\\midrule",
    ]
    for label, case in summary_rows:
        window = case["averaging_window_s"]
        comparison_table.append(
            f"{compact_case_label(label)} & {score_basis_label(case)} & {window[0]:.0f}--{window[1]:.0f} & "
            f"{int(case['time_window_samples']['bulk_holdup_samples'])}/{int(case['time_window_samples']['profile_snapshots'])} & "
            f"{fmt(case['stationarity']['relative_drift'])} & {ranked_score_label(case)} & "
            f"{tex_escape(verdict_short_label(scientific_verdict(case, str(retained['run_id']))))} \\\\"
        )
    comparison_table.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
    (output_dir / "run_comparison_summary.tex").write_text("\n".join(comparison_table))

    validation_audit_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Appendix audit of corrected validation metrics for the retained ladder. $E_{\\varepsilon}/\\sigma$ is reported for the secondary bulk-holdup correlation, while $E_{\\alpha}/\\sigma$ and $E_{U}/\\sigma$ are aggregated over the primary experimental profile planes.}",
        "\\label{tab:validation_audit_appendix}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.17\\textwidth}cccccc>{\\raggedright\\arraybackslash}p{0.15\\textwidth}@{}}",
        "\\toprule",
        "Case & $E_{\\varepsilon}/\\sigma$ & $E_{\\alpha}/\\sigma$ & $E_{U}/\\sigma$ & Struct. risk & Pressure layer & Score & Verdict \\\\",
        "\\midrule",
    ]
    for label, case in rows:
        pressure_label = "quarantined"
        if case.get("feasibility_gate", {}).get("pressure_usable", False):
            pressure_label = fmt(case["dynamic_observables"]["anchor"]["pressure_uncertainty_scaled_error"])
        validation_audit_table.append(
            f"{compact_case_label(label)} & {fmt(case['bulk_holdup']['uncertainty_scaled_error'])} & "
            f"{fmt(gas_uncertainty(case))} & "
            f"{fmt(velocity_uncertainty(case))} & "
            f"{fmt(case['regime_conditioning']['structural_risk_penalty'])} & "
            f"{pressure_label} & "
            f"{ranked_score_label(case)} & "
            f"{tex_escape(verdict_short_label(scientific_verdict(case, str(retained['run_id']))))} \\\\"
        )
    validation_audit_table.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
    (output_dir / "validation_audit_appendix.tex").write_text("\n".join(validation_audit_table))

    run_audit_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Appendix audit of run identities, mesh choices, and numerical-quality metrics.}",
        "\\label{tab:run_comparison_audit}",
        "\\footnotesize",
        "\\begingroup",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.16\\textwidth}>{\\raggedright\\arraybackslash}p{0.12\\textwidth}cccccc@{}}",
        "\\toprule",
        "Case & Run ID & Cells & Window [s] & Suff. & Full-run maxCo & Start-up maxCo & Gate \\\\",
        "\\midrule",
    ]
    for label, case in rows:
        cells = case["mesh_cells"]
        window = case["averaging_window_s"]
        run_audit_table.append(
            f"{compact_case_label(label)} & {tex_wrap_text(compact_run_label(label, case))} & "
            f"{cells[0]}$\\times${cells[1]}$\\times${cells[2]} & "
            f"{window[0]:.0f}--{window[1]:.0f} & "
            f"{'yes' if case.get('window_sufficiency', {}).get('sufficient_for_ranked_direct_comparison', False) else 'no'} & "
            f"{fmt(case['full_run_metrics']['post_startup_max_courant'])} & "
            f"{fmt(case['startup_metrics']['max_courant'])} & {gate_label(case)} \\\\"
        )
    run_audit_table.extend(["\\bottomrule", "\\end{tabularx}", "\\endgroup", "\\end{table}", ""])
    (output_dir / "run_comparison_audit.tex").write_text("\n".join(run_audit_table))

    claims_audit = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Retained-claims audit linking each reported result to its evidence source.}",
        "\\label{tab:retained_claims_audit}",
        "\\footnotesize",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.24\\textwidth}XXc@{}}",
        "\\toprule",
        "Claim or asset & Evidence source & Evidence type & Layer \\\\",
        "\\midrule",
        "Ranking summary & retained run analysis and screening-support summary & machine-readable analysis payload & direct \\\\",
        "Gas-holdup figure & retained run analysis with benchmark profile & regenerated figure asset & direct \\\\",
        "Velocity figure & retained run analysis with benchmark profile & regenerated figure asset & direct \\\\",
        "Dynamic summary & retained run dynamic descriptors and pressure-health audit & machine-readable diagnostic payload & secondary \\\\",
        "Mass-transfer/species table & retained B1 PBM sections plus the DOX-CPL and SAMT-AXD payloads & machine-readable near-coupled species payload & extension \\\\",
        "Benchmark provenance & curated benchmark extraction and literature provenance records & provenance audit & direct \\\\",
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    (output_dir / "retained_claims_audit.tex").write_text("\n".join(claims_audit))

    if args.prescreener:
        prescreener = load(Path(args.prescreener))
        if prescreener is not None:
            top_candidates = prescreener["evaluated_candidates"][:8]
            if "method_family" in prescreener:
                prescreener_table = [
                    "\\begin{table}[H]",
                    "\\centering",
                    "\\caption{Bias-aware distributor-informed reduced-order prescreener used to shortlist expensive CFD branches. Only the eight best-ranked candidates are shown.}",
                    "\\label{tab:prescreener_summary}",
                    "\\small",
                    "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.31\\textwidth}cccccc@{}}",
                    "\\toprule",
                    "Candidate & $d_{50,0}$ [mm] & $g_{\\sigma,0}$ & $\\phi_{src}$ & $r_{src}$ & Bulk proxy & $\\log \\tilde{\\pi}$ \\\\",
                    "\\midrule",
                ]
                for item in top_candidates:
                    prescreener_table.append(
                        f"{tex_wrap_text(item['candidate_id'])} & "
                        f"{fmt(1000.0 * float(item['prior_median_m']))} & {fmt(float(item['prior_gsd']))} & "
                        f"{fmt(float(item['source_core_fraction']))} & {fmt(float(item['source_edge_ratio']))} & "
                        f"{fmt(float(item['bulk_holdup_proxy']))} & {fmt(float(item['surrogate_log_posterior']))} \\\\"
                    )
                prescreener_table.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
            else:
                prescreener_table = [
                    "\\begin{table}[H]",
                    "\\centering",
                    "\\caption{Physics-based reduced-order prescreener used to shortlist expensive CFD branches. Only the eight best-ranked candidates are shown.}",
                    "\\label{tab:prescreener_summary}",
                    "\\small",
                    "\\resizebox{\\textwidth}{!}{%",
                    "\\begin{tabular}{lcccccc}",
                    "\\toprule",
                    "Candidate & Fractions & $d_{32}$ [mm] & $u_{slip}$ [m/s] & $Eo$ & Pred. $\\varepsilon_g$ & Score \\\\",
                    "\\midrule",
                ]
                for item in top_candidates:
                    fractions = "/".join(f"{value:.2f}" for value in item["fractions"])
                    prescreener_table.append(
                        f"{item['candidate_id'].replace('_', ' ')} & {fractions} & {fmt(1000.0 * item['effective_diameter_m'])} & "
                        f"{fmt(item['predicted_slip_velocity_m_per_s'])} & {fmt(item['eotvos_number'])} & "
                        f"{fmt(item['predicted_bulk_holdup'])} & {fmt(item['prescreener_score'])} \\\\"
                    )
                prescreener_table.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}", ""])
            (output_dir / "prescreener_summary.tex").write_text("\n".join(prescreener_table))

    benchmark_mapping_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Benchmark-to-case mapping used for the retained direct comparison.}",
        "\\label{tab:benchmark_case_mapping}",
        "\\small",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.30\\textwidth}>{\\raggedright\\arraybackslash}p{0.20\\textwidth}X@{}}",
        "\\toprule",
        "Mapped item & Benchmark target & Retained branch implementation \\\\",
        "\\midrule",
        f"Geometry & $0.10 \\times 0.50 \\times 0.05$ m & same rectangular domain, retained as thin-3D with two spanwise cells \\\\",
        f"Superficial gas velocity & $U_g = \\SI{{0.002}}{{m/s}}$ & $U_g = \\SI{{{retained['superficial_gas_velocity_m_per_s']:.3f}}}{{m/s}}$ \\\\",
        f"Distributor hole diameter & $d_h = \\SI{{0.2}}{{mm}}$ & same equivalent inlet diameter \\\\",
        "Sample plane & $z = \\SI{0.25}{m}$ & identical cross-column validation plane \\\\",
        "Averaging basis & direct 10--15 s retained ladder & same direct basis with denser late-window sampling \\\\",
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    (output_dir / "benchmark_case_mapping.tex").write_text("\n".join(benchmark_mapping_table))

    pbm = retained.get("population_balance", {})
    distributor = retained.get("distributor_model", {})
    size_groups = f"{1000.0 * float(min(pbm.get('size_groups_m', [0.0]))):.2f}--{1000.0 * float(max(pbm.get('size_groups_m', [0.0]))):.2f} mm ({len(pbm.get('size_groups_m', []))} groups)"
    retained_source_mode = str(distributor.get("source_mode", "collapsed_uniform"))
    retained_source_active = retained_source_mode == "reduced_multi_source" and (
        abs(float(distributor.get("effective_core_fraction", 0.34)) - 0.34) > 0.02
        or abs(float(distributor.get("edge_to_core_velocity_ratio", 0.70)) - 0.70) > 0.05
        or abs(float(distributor.get("left_right_skew", 0.0))) > 0.01
    )
    distributor_prior_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Distributor-conditioned PBM prior for the retained branch. The retained B1 case keeps the inlet prior distributor-aware, but no active retained source deformation is used unless a challenger entry states otherwise explicitly.}",
        "\\label{tab:distributor_prior}",
        "\\small",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.33\\textwidth}>{\\raggedright\\arraybackslash}p{0.22\\textwidth}X@{}}",
        "\\toprule",
        "Item & Retained value & Rationale \\\\",
        "\\midrule",
        f"Transported PBM groups & {size_groups} & Compact support for the benchmark small-bubble regime. \\\\",
        f"Prior family & lognormal density prior & Transparent sparger-informed reduced inlet description. \\\\",
        f"Prior median diameter & \\SI{{{1000.0 * float(pbm.get('prior_median_m', 0.0)):.2f}}}{{mm}} & Anchors the initial injected population near the retained low-superficial-gas benchmark scale. \\\\",
        f"Prior geometric standard deviation & {fmt(float(pbm.get('prior_geometric_standard_deviation', 0.0)))} & Keeps the inlet uncertainty low-dimensional rather than using a static guessed class map. \\\\",
        f"Breakup / coalescence multipliers & {fmt(float(pbm.get('breakup_efficiency_multiplier', 0.0)))} / {fmt(float(pbm.get('coalescence_efficiency_multiplier', 0.0)))} & Low-dimensional PBM calibration. \\\\",
        f"Retained active source deformation & {'yes' if retained_source_active else 'no'} & B1 remains retained with distributor-conditioned priors; source deformation stays inactive unless a challenger branch survives the direct gate with non-trivial values. \\\\",
        f"Retained source core fraction & {fmt(float(distributor.get('effective_core_fraction', 0.34)))} & Reported only for transparency; in the retained collapsed-uniform mode this value is not interpreted as an active fitted source-core width. \\\\",
        f"Retained edge-to-core velocity ratio & {fmt(float(distributor.get('edge_to_core_velocity_ratio', 0.70)))} & Reported only for transparency; the retained branch does not claim a non-trivial active source spread. \\\\",
        f"Retained left-right skew & {fmt(float(distributor.get('left_right_skew', 0.0)))} & Zero skew means the retained B1 branch does not carry a non-trivial left-right source deformation. \\\\",
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    (output_dir / "distributor_prior.tex").write_text("\n".join(distributor_prior_table))

    observable_hierarchy_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Observable hierarchy enforced in the retained URCAPA-TPBM-DAP workflow.}",
        "\\label{tab:observable_hierarchy}",
        "\\small",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.16\\textwidth}>{\\raggedright\\arraybackslash}p{0.34\\textwidth}X@{}}",
        "\\toprule",
        "Layer & Observable set & Ranking role \\\\",
        "\\midrule",
        "Primary direct & corrected bed holdup; gas-holdup profile; liquid axial-velocity profile & Governs retention and direct validation claims. \\\\",
        "Secondary admissibility & low-frequency pressure checks; plume-frequency consistency; numerical-quality diagnostics & Applied only after pressure-health checks pass and cannot overturn direct validation. \\\\",
        "Tertiary extension & \\texttt{HB-URCAPA-TPBM-DOX-CPL} near-coupled dissolved-oxygen transport extension & Reported only after the hydrodynamic ranking is fixed and never used to redefine the hydrodynamic winner. \\\\",
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    (output_dir / "observable_hierarchy.tex").write_text("\n".join(observable_hierarchy_table))

    calibration_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Low-dimensional calibration retained for the current B1 screening winner.}",
        "\\label{tab:parameter_calibration}",
        "\\small",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Parameter & Retained value & Role \\\\",
        "\\midrule",
        f"Breakup efficiency multiplier & {fmt(float(pbm.get('breakup_efficiency_multiplier', 0.0)))} & controls breakup intensity \\\\",
        f"Coalescence efficiency multiplier & {fmt(float(pbm.get('coalescence_efficiency_multiplier', 0.0)))} & controls coalescence intensity \\\\",
        f"Lift coefficient & {fmt(float(retained['lift_coefficients'][0]))} & bounded lateral force correction \\\\",
        f"Burns dispersion sigma & {fmt(float(retained['turbulent_dispersion_sigmas'][0]))} & bounded turbulent-dispersion strength \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    (output_dir / "parameter_calibration.tex").write_text("\n".join(calibration_table))

    project_root = Path(__file__).resolve().parents[1]
    novel_paths = [
        project_root / "results" / "processed" / "urcapa_tpbm_dap_a_20260312_101122_analysis.json",
        project_root / "results" / "processed" / "urcapa_tpbm_dap_a3_20260312_103311_analysis.json",
        project_root / "results" / "processed" / "urcapa_tpbm_dap_a4_20260312_103853_analysis.json",
        project_root / "results" / "processed" / "scbit_tpbm_e1_20260312_195516_analysis.json",
        project_root / "results" / "processed" / "tomi_tpbm_f1_20260312_223450_analysis.json",
        project_root / "results" / "processed" / "tomi_tpbm_f2_20260312_224836_analysis.json",
    ]
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("fclbit_tpbm_g1_*_analysis.json")))
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("clmcd_tpbm_h1_*_analysis.json")))
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("clmcd_tpbm_h2_*_analysis.json")))
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("ccibmorph_tpbm_j2_*_analysis.json")))
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("cafdfilt_tpbm_k1_*_analysis.json")))
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("cafdfilt_tpbm_k2_*_analysis.json")))
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("mgfc_tpbm_m1_*_analysis.json")))
    novel_paths.extend(sorted((project_root / "results" / "processed").glob("mgfc_tpbm_m2_*_analysis.json")))
    extra_novel = [load(path) for path in novel_paths if path.exists()]
    novel_cases = [case for _, case in rows if case.get("case_name") == "novel"] + [case for case in extra_novel if case is not None]
    seen_runs = set()
    filtered_novel: list[dict[str, object]] = []
    for case in novel_cases:
        run_id = str(case["run_id"])
        if run_id in seen_runs:
            continue
        seen_runs.add(run_id)
        filtered_novel.append(case)

    verdict_table = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Appendix ledger of attempted novel-method branches. Scientific negatives that completed the analysis path are separated from operational negatives that stopped before a ranked scientific comparison was possible.}",
        "\\label{tab:novel_methods_verdicts}",
        "\\footnotesize",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.11\\textwidth}>{\\raggedright\\arraybackslash}p{0.15\\textwidth}>{\\raggedright\\arraybackslash}Xcccc@{}}",
        "\\toprule",
        "Case & Negative class & Method family & Gate & Suff. & Bulk rel. err. & Verdict \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textbf{Scientific negatives and non-retained scientific branches}} \\\\",
    ]
    for case in filtered_novel:
        verdict = scientific_verdict(case, str(retained["run_id"]))
        verdict_table.append(
            f"{tex_wrap_text(candidate_tag(str(case['run_id'])))} & scientific & {tex_wrap_text(family_short_label(case))} & "
            f"{gate_label(case)} & "
            f"{'yes' if case.get('window_sufficiency', {}).get('sufficient_for_ranked_direct_comparison', False) else 'no'} & "
            f"{fmt(case['bulk_holdup']['relative_error'])} & {tex_escape(verdict_short_label(verdict))} \\\\"
        )
    verdict_table.append("\\midrule")
    verdict_table.append("\\multicolumn{7}{@{}l}{\\textbf{Operational negatives preserved outside the ranked scientific window}} \\\\")
    for payload in operational_stop_rows(project_root):
        verdict_table.append(
            f"{tex_wrap_text(candidate_tag(str(payload.get('run_id', 'stop'))))} & operational & {tex_wrap_text(stop_family_label(payload))} & "
            f"operational stop & no & n/a & {tex_escape(str(payload.get('status', 'operational negative result')).replace('_', ' '))} \\\\"
        )
    verdict_table.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
    (output_dir / "novel_methods_verdicts.tex").write_text("\n".join(verdict_table))

    if args.posterior:
        posterior = load(Path(args.posterior))
        if posterior is not None:
            actual_runs = posterior.get("actual_runs", [])
            actual_weight_lookup = {}
            for item in posterior.get("posterior", {}).get("top_candidates", []):
                if item.get("evaluation_basis") == "actual_cfd" and item.get("run_id"):
                    actual_weight_lookup[str(item["run_id"])] = float(item.get("posterior_weight", 0.0))
            weighted_actuals: list[tuple[dict[str, object], float]] = []
            weight_values: list[float] = []
            for item in actual_runs:
                analysis = load(project_root / str(item["analysis_path"]))
                if analysis is None:
                    continue
                if not ranked_direct_case(analysis):
                    continue
                weight = actual_weight_lookup.get(str(analysis["run_id"]), math.exp(-float(analysis["final_ranking_score"])))
                weighted_actuals.append((analysis, weight))
                weight_values.append(weight)
            total_weight = sum(weight_values) if weight_values else 1.0
            actual_weights = [weight / total_weight for weight in weight_values] if weight_values else []
            bayes_summary = [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Bias-aware confirmation summary for the expensive thin-3D TPBM candidates. Screening-support weights are normalized over the admissible, directly comparable, sample-sufficient confirmations only, while retention itself is still decided by the capped-secondary continuity score.}",
                "\\label{tab:bayes_actual_summary}",
                "\\footnotesize",
                "\\begin{tabularx}{\\textwidth}{@{}c>{\\raggedright\\arraybackslash}Xcccccc@{}}",
                "\\toprule",
                "Cand. & Family & Prior median [mm] & GSD & Bulk rel. err. & Gas IPE & Velocity IPE & Posterior mass \\\\",
                "\\midrule",
            ]
            for analysis, weight in weighted_actuals:
                pbm = analysis["population_balance"]
                family = family_short_label(analysis)
                bayes_summary.append(
                    f"{candidate_tag(str(analysis['run_id']))} & {tex_wrap_text(family)} & "
                    f"{fmt(1000.0 * float(pbm['prior_median_m']))} & {fmt(float(pbm['prior_geometric_standard_deviation']))} & "
                    f"{fmt(float(analysis['bulk_holdup']['relative_error']))} & "
                    f"{fmt(gas_ipe(analysis))} & "
                    f"{fmt(velocity_ipe(analysis))} & "
                    f"{fmt(weight / total_weight)} \\\\"
                )
            bayes_summary.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
            (output_dir / "bayes_actual_summary.tex").write_text("\n".join(bayes_summary))

            if weighted_actuals:
                interval_table = [
                    "\\begin{table}[H]",
                    "\\centering",
                    "\\caption{Screening-level support intervals over the confirmed screening-continuation TPBM candidates. These intervals summarize the expensive confirmations and remain screening-level rather than fully converged.}",
                    "\\label{tab:bayes_posterior_intervals}",
                    "\\small",
                    "\\begin{tabular}{lccc}",
                    "\\toprule",
                    "Quantity & 5\\% & 50\\% & 95\\% \\\\",
                    "\\midrule",
                ]
                interval_fields = [
                    ("Prior median [mm]", [1000.0 * float(a["population_balance"]["prior_median_m"]) for a, _ in weighted_actuals]),
                    ("Prior GSD [-]", [float(a["population_balance"]["prior_geometric_standard_deviation"]) for a, _ in weighted_actuals]),
                    ("Breakup multiplier [-]", [float(a["population_balance"]["breakup_efficiency_multiplier"]) for a, _ in weighted_actuals]),
                    ("Coalescence multiplier [-]", [float(a["population_balance"]["coalescence_efficiency_multiplier"]) for a, _ in weighted_actuals]),
                    ("Lift coefficient [-]", [float(a["lift_coefficients"][0]) for a, _ in weighted_actuals]),
                    ("Burns dispersion sigma [-]", [float(a["turbulent_dispersion_sigmas"][0]) for a, _ in weighted_actuals]),
                    ("Bulk rel. err. [-]", [float(a["bulk_holdup"]["relative_error"]) for a, _ in weighted_actuals]),
                    ("Gas IPE [-]", [gas_ipe(a) for a, _ in weighted_actuals]),
                    ("Velocity IPE [-]", [velocity_ipe(a) for a, _ in weighted_actuals]),
                ]
                for label, values in interval_fields:
                    interval_table.append(
                        f"{label} & {fmt(weighted_quantile(values, actual_weights, 0.05))} & "
                        f"{fmt(weighted_quantile(values, actual_weights, 0.50))} & "
                        f"{fmt(weighted_quantile(values, actual_weights, 0.95))} \\\\"
                    )
                interval_table.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
                (output_dir / "bayes_posterior_intervals.tex").write_text("\n".join(interval_table))

            predictive_rows = [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Posterior-predictive checks for the admissible direct-comparison candidates. Coverage below 0.5 indicates that the model still misses more than half of the benchmark profile points within the estimated uncertainty band.}",
                "\\label{tab:posterior_predictive_checks}",
                "\\small",
                "\\begin{tabular}{lcccc}",
                "\\toprule",
                "Cand. & Bulk in band & Gas coverage & Velocity coverage & Where it still fails \\\\",
                "\\midrule",
            ]
            for analysis, _ in weighted_actuals:
                ppc = analysis.get("posterior_predictive_checks", {})
                failures = []
                if not ppc.get("bulk_holdup", {}).get("within_uncertainty_band", False):
                    failures.append("bulk")
                if not ppc.get("gas_holdup_profile", {}).get("within_screening_band", False):
                    failures.append("gas profile")
                if not ppc.get("liquid_velocity_profile", {}).get("within_screening_band", False):
                    failures.append("velocity profile")
                predictive_rows.append(
                    f"{candidate_tag(str(analysis['run_id']))} & "
                    f"{'yes' if ppc.get('bulk_holdup', {}).get('within_uncertainty_band', False) else 'no'} & "
                    f"{fmt(float(ppc.get('gas_holdup_profile', {}).get('pointwise_coverage_fraction', math.nan)))} & "
                    f"{fmt(float(ppc.get('liquid_velocity_profile', {}).get('pointwise_coverage_fraction', math.nan)))} & "
                    f"{tex_escape(', '.join(failures) if failures else 'none')} \\\\"
                )
            predictive_rows.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
            (output_dir / "posterior_predictive_checks.tex").write_text("\n".join(predictive_rows))

            if args.stopping:
                stopping = load(Path(args.stopping))
                concentration = stopping.get("screening_support_concentration", {})
                predictive = stopping.get("posterior_predictive_improvement", {})
                plateau = stopping.get("direct_score_plateau", {})
                recommendation = stopping.get("overall_recommendation", {})
                concentration_text = (
                    f"top mass {fmt(float(concentration.get('top_weight', math.nan)))}; "
                    f"effective confirmed candidates {fmt(float(concentration.get('effective_candidate_count', math.nan)))}"
                )
                predictive_text = (
                    f"{candidate_tag(str(predictive.get('best_run_id', 'n/a')))} improves the score over "
                    f"{candidate_tag(str(predictive.get('reference_run_id', 'n/a')))} while the raw velocity error does not improve monotonically"
                )
                plateau_text = "later admissible confirmations show no material score gain"
                stopping_rows = [
                    "\\begin{table}[H]",
                    "\\centering",
                    "\\caption{Sequential stopping diagnostics for the screening-level discrepancy-aware continuation. These rules formalize why the current expensive-stage evidence was halted after the B1/B2 and source-informed confirmations rather than extended into another low-value confirmation pass.}",
                    "\\label{tab:sequential_stopping}",
                    "\\small",
                    "\\begin{tabularx}{\\textwidth}{@{}p{0.23\\textwidth}p{0.15\\textwidth}X@{}}",
                    "\\toprule",
                    "Rule & Status & Evidence from the confirmed runs \\\\",
                    "\\midrule",
                    f"Screening support concentration & {tex_escape(str(concentration.get('status', 'n/a')))} & {tex_escape(concentration_text)} \\\\",
                    f"Score improvement vs. A4 & {tex_escape(str(predictive.get('status', 'n/a')))} & {predictive_text} \\\\",
                    f"Direct-score plateau & {tex_escape(str(plateau.get('status', 'n/a')))} & {plateau_text} \\\\",
                    f"Current recommendation & {tex_escape(str(recommendation.get('status', 'n/a')))} & {tex_escape(str(recommendation.get('message', '')))} \\\\",
                    "\\bottomrule",
                    "\\end{tabularx}",
                    "\\end{table}",
                    "",
                ]
                (output_dir / "sequential_stopping_summary.tex").write_text("\n".join(stopping_rows))

            pareto_pool = pareto_candidate_rows(rows)
            seen_pareto = {str(case["run_id"]) for case in pareto_pool}
            for case in filtered_novel:
                run_id = str(case["run_id"])
                if run_id in seen_pareto or not ranked_direct_case(case):
                    continue
                pareto_pool.append(case)
                seen_pareto.add(run_id)
            pareto_cases = sorted(pareto_pool, key=lambda case: float(case["final_ranking_score"]))
            pareto_front_ids = {str(case["run_id"]) for case in pareto_front_rows(pareto_cases)}
            retained_on_front = str(retained["run_id"]) in pareto_front_ids
            caption = (
                "Direct-observable candidate pool for the admissible, directly comparable, sample-sufficient cases. "
                "The final column flags membership on the raw non-dominated front defined only by the experimental gas-profile "
                "and liquid-velocity errors."
            )
            if not retained_on_front:
                caption += (
                    " The retained winner is absent from that raw front and is therefore kept only because its capped-secondary "
                    "continuity score remains the best audited balance after the direct gate and secondary penalties are applied."
                )
            pareto_rows = [
                "\\begin{table}[H]",
                "\\centering",
                f"\\caption{{{caption}}}",
                "\\label{tab:pareto_summary}",
                "\\small",
                "\\begin{tabular}{lccccc}",
                "\\toprule",
                "Cand. & Bulk rel. err. & Gas IPE & Velocity IPE & Continuity score & Raw Pareto front \\\\",
                "\\midrule",
            ]
            for analysis in pareto_cases:
                pareto_rows.append(
                    f"{candidate_tag(str(analysis['run_id']))} & "
                    f"{fmt(float(analysis['bulk_holdup']['relative_error']))} & "
                    f"{fmt(gas_ipe(analysis))} & "
                    f"{fmt(velocity_ipe(analysis))} & "
                    f"{fmt(float(analysis['final_ranking_score']))} & "
                    f"{'yes' if str(analysis['run_id']) in pareto_front_ids else 'no'} \\\\"
                )
            pareto_rows.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
            (output_dir / "pareto_summary.tex").write_text("\n".join(pareto_rows))

    if args.robustness:
        robustness = load(Path(args.robustness))
        if robustness is not None:
            winner_frequency = robustness.get("weight_robustness", {}).get("winner_frequency", {})
            robustness_rows = [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Retention robustness under reasonable score-weight perturbations. The weight sweep perturbs the direct gas/velocity split, uncertainty residuals, and both capped-secondary layers while preserving the same admissibility and direct-comparability gate.}",
                "\\label{tab:retention_robustness}",
                "\\small",
                "\\begin{tabular}{lcc}",
                "\\toprule",
                "Cand. & Win count & Win fraction \\\\",
                "\\midrule",
            ]
            for run_id, item in winner_frequency.items():
                robustness_rows.append(
                    f"{tex_escape(candidate_tag(str(run_id)))} & {int(item['wins'])} & {fmt(float(item['fraction']))} \\\\"
                )
            robustness_rows.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
            (output_dir / "retention_robustness.tex").write_text("\n".join(robustness_rows))

            leave_one_rows = [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Leave-one-observable-out ranking checks for the retained ladder. A retained-winner rank above one marks a vulnerability to that omission rather than a hidden positive result.}",
                "\\label{tab:leave_one_out}",
                "\\small",
                "\\begin{tabular}{lcc}",
                "\\toprule",
                "Omitted observable & Winning candidate & Retained-winner rank \\\\",
                "\\midrule",
            ]
            for key, item in robustness.get("leave_one_observable_out", {}).items():
                omit_label = {
                    "omit_gas_profile": "Gas profile",
                    "omit_liquid_velocity": "Liquid velocity",
                    "omit_bulk_holdup": "Bulk holdup",
                    "omit_pressure": "Pressure",
                }.get(key, key)
                leave_one_rows.append(
                    f"{omit_label} & {candidate_tag(str(item['winner_run_id']))} & {int(item['retained_winner_rank'])} \\\\"
                )
            leave_one_rows.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
            (output_dir / "leave_one_out.tex").write_text("\n".join(leave_one_rows))

    literature_table_source = Path(__file__).resolve().parents[1] / "literature" / "metadata" / "literature_catalog.csv"
    if not literature_table_source.exists():
        literature_table_source = Path(__file__).resolve().parents[1] / "literature" / "review_matrix.csv"
    if literature_table_source.exists():
        with literature_table_source.open() as handle:
            review_rows = list(csv.DictReader(handle))
        literature_table = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Open-access literature used in the current manuscript. The table separates source provenance from adoption decisions so the journal text can distinguish what was implemented from what was only used to bound claims.}",
            "\\label{tab:literature_comparison}",
            "\\footnotesize",
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.20\\textwidth}c>{\\raggedright\\arraybackslash}p{0.18\\textwidth}>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}X@{}}",
            "\\toprule",
            "Paper & Year & Open-access provenance & Contribution & Adoption in this paper \\\\",
            "\\midrule",
        ]
        selected_rows = [
            row
            for row in review_rows
            if str(row.get("cited_in_report", "")).strip().lower() == "yes"
            and int(str(row.get("year", "0") or 0)) >= 2023
            and is_research_literature_row(row)
        ] or [row for row in review_rows if is_research_literature_row(row)]
        priority_terms = [
            "Three-Dimensional CFD Simulations for Characterization of a Rectangular Bubble Column",
            "Reduced-Order",
            "Anchoring CFD Models to Real-World Bubble Columns Using Wall Pressure Fluctuations",
            "Upper Boundary",
            "Bayesian",
            "Effects of Surfactants on Bubble-Induced Turbulence",
            "Interfacial Vorticity",
            "Two-group bubble size distribution",
            "two-equation subgrid-scale",
            "Taylor Dispersion of Bubble Swarms Rising in Quiescent Liquid",
            "Influence of Bubble Shape on Mass Transfer",
            "Updated Review on the Available Methods",
            "Current Limitations for Predicting Liquid Dispersion",
        ]
        prioritized_rows: list[dict[str, str]] = []
        used_titles: set[str] = set()
        for term in priority_terms:
            for row in selected_rows:
                title = str(row.get("title", ""))
                if title in used_titles or term.lower() not in title.lower():
                    continue
                prioritized_rows.append(row)
                used_titles.add(title)
                break
        for row in selected_rows:
            title = str(row.get("title", ""))
            if title in used_titles:
                continue
            prioritized_rows.append(row)
            used_titles.add(title)
        selected_rows = prioritized_rows[:12]
        for row in selected_rows:
            literature_table.append(
                f"{tex_wrap_text(literature_citation_label(row))} & {tex_wrap_text(row['year'])} & "
                f"{tex_wrap_text(literature_provenance(row))} & {tex_wrap_text(row['model_terms_informed'])} & "
                f"{tex_wrap_text(literature_adoption_note(row))} \\\\"
            )
        literature_table.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
        (output_dir / "literature_comparison.tex").write_text("\n".join(literature_table))

        theory_refresh_path = Path(__file__).resolve().parents[1] / "results" / "processed" / "latest_theory_refresh.json"
        theory_payload = load(theory_refresh_path)
        theory_rows = [
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Concise adopted/considered/deferred/retired theory map after the 2024--2026 refresh. This table ties the literature update directly to the route choice for the current pass.}",
            "\\label{tab:theory_route_map}",
            "\\footnotesize",
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.23\\textwidth}>{\\raggedright\\arraybackslash}p{0.23\\textwidth}cX@{}}",
            "\\toprule",
            "Route or theory & Key refreshed source(s) & Status & Role in this pass \\\\",
            "\\midrule",
        ]
        if theory_payload is not None:
            for route in theory_payload.get("routes", []):
                source_labels = "; ".join(
                    tex_wrap_text(str(source.get("label", "")))
                    for source in route.get("key_sources", [])
                    if str(source.get("label", "")).strip()
                )
                theory_rows.append(
                    f"{tex_wrap_text(str(route.get('label', '')))} & "
                    f"{source_labels or tex_wrap_text('open-access refresh audit')} & "
                    f"{tex_wrap_text(str(route.get('status', '')))} & "
                    f"{tex_wrap_text(str(route.get('role_in_this_pass', '')))} \\\\"
                )
        else:
            theory_rows.extend(
                [
                    "Benchmark discipline, outlet handling, and long-window rules & Schlegel 2025; Kovats and Zahringer 2024 & adopted & Used directly in the retained validation gate, averaging-window rule, and maturity language. \\\\",
                    "Bias-aware surrogate-assisted calibration & Hassanaly 2025; Pyla 2026 & adopted & Used directly in the retained screening logic and the low-dimensional challenger prescreener. \\\\",
                    "Shape-aware and axial-dispersion-aware transfer extension & Nizovtseva 2025; Nedeltchev 2025/2026; Marchini 2025 & adopted & Implemented as HB-URCAPA-TPBM-SAMT-AXD on retained B1. \\\\",
                    "Surfactant-aware drag and BIT envelopes & Liao 2024/2025; Hayashi 2025 & adopted & Used only to bound transfer-side uncertainty and contamination-aware interpretation. \\\\",
                    "True grouped-population or morphology-adaptive hydrodynamics & Xiao 2025; Krull et al. 2024 & retired & Audited first, then retired because no same-benchmark local implementation could be verified cleanly. \\\\",
                    "Filtered or LES Euler--Euler continuation & Krull et al. 2024; Gonz{\\'a}lez et al. 2026 & deferred & Scientifically relevant, but not selected because it would require a different stack and higher cost before fixing the current benchmark gaps. \\\\",
                    "Coupled reactive or scalar transport & Omidi and Baumann 2025 & deferred & Feasible in principle, but not promoted until the hydrodynamic base is stronger. \\\\",
                ]
            )
        theory_rows.extend([
            "\\bottomrule",
            "\\end{tabularx}",
            "\\end{table}",
            "",
        ])
        (output_dir / "theory_route_map.tex").write_text("\n".join(theory_rows))

    if args.option1_audit:
        option1 = load(Path(args.option1_audit))
        if option1 is not None:
            blockers = " ".join(option1.get("blockers", []))
            decision_basis = option1.get("decision_basis", {})
            compatibility_rows = [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Solver-compatibility audit for the Option 1 morphology-adaptive or grouped hydrodynamic route. Capability sources are reported here as methodology support rather than as research literature.}",
                "\\label{tab:solver_compatibility_audit}",
                "\\small",
                "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{0.22\\textwidth}>{\\raggedright\\arraybackslash}p{0.18\\textwidth}>{\\raggedright\\arraybackslash}p{0.14\\textwidth}X@{}}",
                "\\toprule",
                "Audit item & Local evidence & Verdict & Interpretation \\\\",
                "\\midrule",
                f"Foundation PBM and scalar capability & {tex_wrap_text('PBM boundary support and dissolving/reacting bubble-column tutorials detected')} & pass & {tex_wrap_text('The stock stack can support PBM and dissolved-species infrastructure in principle.')} \\\\",
                f"Public grouped or morphology-adaptive theory & {tex_wrap_text('Open literature and full-text grouped successor records are present')} & pass & {tex_wrap_text('The route remains scientifically live in the literature refresh; it is not retired by lack of public theory.')} \\\\",
                f"Morphology-adaptive same-benchmark mapping & {tex_wrap_text('Sommer baseline listed; no same-geometry morphology case listed')} & {'pass' if decision_basis.get('same_benchmark_mapping_clean', False) else 'retired'} & {tex_wrap_text(blockers)} \\\\",
                f"Locally auditable without stack change & {tex_wrap_text('No local HZDR morphology code base detected')} & {'pass' if decision_basis.get('locally_auditable_without_stack_change', False) else 'retired'} & {tex_wrap_text('The route would presently require stack import or benchmark remapping, so it remains retired for this pass only on auditability grounds.')} \\\\",
                f"HZDR/Foundation compatibility path & {tex_wrap_text('Repository snapshot inspected through the local audit manifest')} & audit only & {tex_wrap_text('Used only to justify or retire the route; not counted as literature-review evidence.')} \\\\",
                "\\bottomrule",
                "\\end{tabularx}",
                "\\end{table}",
                "",
            ]
            (output_dir / "solver_compatibility_audit.tex").write_text("\n".join(compatibility_rows))


if __name__ == "__main__":
    main()
