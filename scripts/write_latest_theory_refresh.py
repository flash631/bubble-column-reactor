#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path | None) -> dict[str, object] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def catalog_row_by_doi(rows: list[dict[str, str]], doi: str) -> dict[str, str] | None:
    for row in rows:
        if str(row.get("doi", "")).strip() == doi:
            return row
    return None


def source_entry(rows: list[dict[str, str]], doi: str, fallback_label: str) -> dict[str, str]:
    row = catalog_row_by_doi(rows, doi)
    label = fallback_label
    if row is not None:
        author_token = str(row.get("authors", "")).split(" and ")[0].split(",")[0].strip()
        author_token = re.sub(r"\\['`^\"~=\.ckuvHtbdr]\{?([A-Za-z])\}?", r"\1", author_token)
        author_token = re.sub(r"[{}\\]", "", author_token).strip()
        year = str(row.get("year", "")).strip()
        if author_token and year:
            label = f"{author_token} {year}"
        elif str(row.get("title", "")).strip():
            label = str(row["title"])
    return {"label": label, "doi": doi}


def summary_metrics(payload: dict[str, object]) -> dict[str, object]:
    return {
        "run_id": str(payload.get("run_id", "")),
        "score": float(payload["final_ranking_score"]),
        "bulk_relative_error": float(payload["bulk_holdup"]["relative_error"]),
        "gas_ipe": float(payload["primary_direct_metrics"]["gas_profile_integrated_error"]),
        "velocity_ipe": float(payload["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
        "g_adm": int(bool(payload.get("decision_logic", {}).get("G_adm", False))),
        "s_suff": int(bool(payload.get("decision_logic", {}).get("S_suff", False))),
        "d_cmp": int(bool(payload.get("decision_logic", {}).get("D_cmp", False))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--winner-analysis", required=True)
    parser.add_argument("--structural-analysis", required=True)
    parser.add_argument("--challenger-analysis", required=True)
    parser.add_argument("--species-route", required=True)
    parser.add_argument("--species-audit", required=True)
    parser.add_argument("--hydro-audit", required=True)
    parser.add_argument("--option1-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    catalog_rows = list(csv.DictReader(Path(args.catalog).open()))
    winner = load_json(Path(args.winner_analysis))
    structural = load_json(Path(args.structural_analysis))
    challenger = load_json(Path(args.challenger_analysis))
    species_route = load_json(Path(args.species_route))
    species_audit = load_json(Path(args.species_audit))
    hydro_audit = load_json(Path(args.hydro_audit))
    option1_audit = load_json(Path(args.option1_audit))
    if winner is None or structural is None or challenger is None or species_route is None or species_audit is None or hydro_audit is None or option1_audit is None:
        raise RuntimeError("Missing required inputs for theory-refresh payload.")

    structural_long_path = Path(args.structural_analysis).with_name(f"{structural['run_id']}_avg14_20_analysis.json")
    challenger_long_path = Path(args.challenger_analysis).with_name(f"{challenger['run_id']}_avg14_20_analysis.json")
    structural_long = load_json(structural_long_path)
    challenger_long = load_json(challenger_long_path)

    option1_basis = option1_audit.get("decision_basis", {})
    species_positive = species_audit.get("current_positive_result", {})

    output = {
        "audit_date": "2026-03-15",
        "corpus_window": "2024-2026 with 2023 benchmark foundation retained",
        "research_only_literature_review": True,
        "active_corpus_policy": {
            "allowed_active_artifacts": ["PDF", "TXT full text"],
            "holding_artifacts_do_not_count_as_active_corpus": True,
            "active_catalog_path": "literature/metadata/literature_catalog.json",
            "review_matrix_path": "literature/review_matrix.csv",
            "provenance_notes_path": "literature/source_provenance_notes.txt",
        },
        "option1_verdict": {
            "option_id": str(option1_audit.get("option_id", "OPTION1_TRUE_MORPHOLOGY_ADAPTIVE_MULTIFIELD_PILOT")),
            "status": "retired" if not bool(option1_audit.get("feasible", False)) else "pilot_permitted",
            "public_theory_exists": bool(option1_basis.get("public_theory_exists", True)),
            "locally_installed_route_present": bool(option1_basis.get("locally_installed_route_present", False)),
            "same_benchmark_mapping_clean": bool(option1_basis.get("same_benchmark_mapping_clean", False)),
            "locally_auditable_without_stack_change": bool(option1_basis.get("locally_auditable_without_stack_change", False)),
            "reason": (
                "Public grouped or morphology-adaptive theory exists and a grouped successor is locally readable, "
                "but this project still lacks a locally installed same-benchmark multifield path that can be audited without stack changes."
            ),
        },
        "targeted_hydrodynamic_audit": hydro_audit,
        "structural_confirmation": {
            "route_id": "hbspan4_tpbm_n1",
            "classification": "bounded wider thin-3D structural confirmation of retained B1",
            "same_basis_10_15": summary_metrics(structural),
            "long_window_14_20": summary_metrics(structural_long) if structural_long is not None else None,
            "reading": (
                "Widening the retained thin-3D structure improves the primary direct gas and liquid profiles on the ranked window, "
                "but it does not beat retained B1 on audited score and the later confirmation remains non-comparable."
            ),
        },
        "selected_challenger_route": {
            "route_id": "hb_urcapa_tpbm_pacffc",
            "status": "tested_not_promoted",
            "selection_basis": (
                "The wider thin-3D confirmation improved the ranked-window direct observables without becoming the new retained solution, "
                "so exactly one pressure-anchored contamination-aware filtered continuation was implemented on that widened evidence base."
            ),
        },
        "species_promotion": {
            "method_id": str(species_route.get("method_id", "")),
            "acronym": str(species_route.get("acronym", "")),
            "classification": str(species_route.get("classification", "")),
            "positive_result_statement": str(species_route.get("positive_result_statement", "")),
            "scientific_verdict": str(species_route.get("scientific_verdict", "")),
            "limitations": list(species_route.get("limitations", [])),
            "current_positive_result": species_positive,
        },
        "retained_hydrodynamic_truth": {
            **summary_metrics(winner),
        },
        "challenger_envelope_truth": {
            **summary_metrics(challenger),
            "long_window_14_20": summary_metrics(challenger_long) if challenger_long is not None else None,
        },
        "routes": [
            {
                "route_id": "long_window_outlet_discipline",
                "label": "Long-window statistics and upper-boundary discipline",
                "status": "adopted",
                "role_in_this_pass": (
                    "Used directly in the retained 10--15 s gate, the later 14--20 s confirmation, "
                    "and the targeted no-change outlet audit for B1."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.3390/fluids9060126", "Kovats 2024"),
                    source_entry(catalog_rows, "10.1007/s42757-025-0241-6", "Schlegel 2025"),
                ],
            },
            {
                "route_id": "wider_thin3d_structural_confirmation",
                "label": "Wider thin-3D structural confirmation",
                "status": "implemented",
                "role_in_this_pass": (
                    "Implemented directly before the theory-refresh closure test. It improved the ranked-window direct profiles "
                    "but did not beat retained B1 on audited score and remained non-comparable on the later confirmation window."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.3390/mi17020191", "Ganguli 2026"),
                    source_entry(catalog_rows, "10.1007/s42757-025-0241-6", "Schlegel 2025"),
                ],
            },
            {
                "route_id": "wall_pressure_secondary_anchor",
                "label": "Wall-pressure-based closure anchoring",
                "status": "adopted",
                "role_in_this_pass": (
                    "Retained only as a capped secondary health signal and calibration bound; it does not define "
                    "the winner and it is not upgraded to direct validation."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.1021/acsengineeringau.5c00090", "Kumar 2026"),
                ],
            },
            {
                "route_id": "surrogate_bayesian_pbm_calibration",
                "label": "Surrogate-assisted PBM prescreening and discrepancy-aware calibration",
                "status": "adopted",
                "role_in_this_pass": (
                "Used directly in the retained screening logic and in the three-parameter dissolved-species "
                "prescreener ahead of the near-coupled species confirmation."
            ),
                "key_sources": [
                    source_entry(catalog_rows, "10.1016/j.cherd.2025.01.034", "Hassanaly 2025"),
                    source_entry(catalog_rows, "10.1021/acsengineeringau.5c00101", "Pyla 2026"),
                ],
            },
            {
                "route_id": "surfactant_contamination_drag_bit",
                "label": "Surfactant- and contamination-aware drag, mobility, and BIT bounds",
                "status": "adopted",
                "role_in_this_pass": (
                "Used to bound contamination and mobility effects for MGFC interpretation and for the "
                "dissolved-oxygen transfer correction without claiming a resolved surfactant field."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.1017/jfm.2023.614", "Mathai 2023"),
                    source_entry(catalog_rows, "10.1016/j.ijmultiphaseflow.2025.105173", "Hayashi 2025"),
                ],
            },
            {
                "route_id": "pacffc_filtered_continuation",
                "label": "Pressure-anchored contamination-aware filtered continuation",
                "status": "tested",
                "role_in_this_pass": (
                    "Implemented as the one primary theory-refresh hydrodynamic route on the widened structural basis. "
                    "It improved the ranked-window direct gas and liquid profiles and slightly relieved the widened-case bulk bias, "
                    "but it did not beat retained B1 on audited score and lost liquid-velocity quality on the later confirmation window."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.1021/acsengineeringau.5c00090", "Kumar 2026"),
                    source_entry(catalog_rows, "10.1016/j.ijmultiphaseflow.2025.105173", "Hayashi 2025"),
                    source_entry(catalog_rows, "10.1016/j.ces.2024.119909", "Krull 2024"),
                ],
            },
            {
                "route_id": "near_coupled_transient_oxygen_transport",
                "label": "Near-coupled transient dissolved-oxygen transport with gas-side depletion",
                "status": "implemented",
                "role_in_this_pass": (
                    "Kept as the bounded species-side continuation after the hydrodynamic decision. The forensic repair fixed the "
                    "earlier zero-closure postprocessing bug, but the corrected route still fails oxygen mass balance and therefore remains a mechanistic negative."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.3390/fluids10100269", "Nizovtseva 2025"),
                    source_entry(catalog_rows, "10.1017/jfm.2025.103169", "Diotallevi 2025"),
                    source_entry(catalog_rows, "10.3390/fluids10020029", "Nedeltchev 2025"),
                    source_entry(catalog_rows, "10.1016/j.cej.2025.163301", "Omidi 2025"),
                ],
            },
            {
                "route_id": "audited_one_way_species_positive",
                "label": "Audited one-way dissolved-oxygen continuation",
                "status": "positive",
                "role_in_this_pass": (
                    "The hard value-consistency audit re-established DOSET-1W as the current transport-side positive result "
                    "because it retains a consistent apparent effective kLa definition and avoids the near-unity mass-balance failure exposed in DOX-CPL."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.3390/fluids10100269", "Nizovtseva 2025"),
                    source_entry(catalog_rows, "10.3390/fluids10020029", "Nedeltchev 2025"),
                    source_entry(catalog_rows, "10.3390/fluids11020044", "Nedeltchev 2026"),
                ],
            },
            {
                "route_id": "morphology_adaptive_multifield_foundation",
                "label": "Morphology-adaptive or multifield Euler-Euler route",
                "status": "retired",
                "role_in_this_pass": (
                    "Public theory remains scientifically live and a grouped successor is locally readable, "
                    "but the current stack still lacks a same-benchmark locally auditable multifield implementation path without stack changes."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.1360/nso/20240045", "Xiao 2025"),
                ],
            },
            {
                "route_id": "filtered_or_les_euler_euler",
                "label": "Filtered or LES Euler-Euler continuation",
                "status": "deferred",
                "role_in_this_pass": (
                    "Scientifically credible and partly represented in the local corpus, but deferred because the filtered-grid source is only a holding artifact "
                    "locally and the SGS route is not yet benchmark-mapped to the present Sommer case."
                ),
                "key_sources": [
                    source_entry(catalog_rows, "10.1016/j.ces.2024.119909", "Krull 2024"),
                    source_entry(catalog_rows, "10.1016/j.ces.2025.122847", "Gonzalez 2026"),
                ],
            },
            {
                "route_id": "reactive_transport_cfd_coupling",
                "label": "Fully coupled reactive or dissolved-species transport",
                "status": "deferred",
                "role_in_this_pass": (
                    "Kept visible as a successor route beyond the present bounded near-coupled pass; full chemistry coupling would still exceed the audited scope of this repair run."
                ),
                "key_sources": [source_entry(catalog_rows, "10.1016/j.cej.2025.163301", "Omidi 2025")],
            },
        ],
        "capability_support_sources": [
            {
                "label": "HZDR Multiphase Cases Repository README",
                "type": "repository README",
                "local_artifact_path": "literature/papers/2025_Multiphase_Cases_Repository_by_HZDR_for_OpenFOAM_Foundation_Software_README.txt",
            },
            {"label": "OpenFOAM v13 User Guide", "type": "official documentation"},
            {"label": "OpenFOAM 13 Released", "type": "official release note"},
        ],
    }
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
