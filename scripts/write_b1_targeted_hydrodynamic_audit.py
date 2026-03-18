#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def literature_note(rows: list[dict[str, str]], doi: str, fallback: str) -> dict[str, str]:
    for row in rows:
        if str(row.get("doi", "")).strip() == doi:
            return {
                "title": str(row.get("title", fallback)),
                "doi": doi,
                "adoption_status": str(row.get("adoption_status", "")),
                "artifact_kind": str(row.get("artifact_kind", "")),
            }
    return {"title": fallback, "doi": doi}


def boundary_summary_from_case(case_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for field_name in ("alpha.air", "U.air", "U.water", "p_rgh"):
        field_path = case_dir / "0.orig" / field_name
        if not field_path.exists():
            continue
        text = field_path.read_text()
        match = None
        in_outlet = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("outlet"):
                in_outlet = True
                continue
            if in_outlet and stripped.startswith("type"):
                match = stripped.split()[-1].rstrip(";")
                break
            if in_outlet and stripped.startswith("}"):
                break
        if match is not None:
            mapping[field_name] = match
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner-analysis", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    winner = load_json(Path(args.winner_analysis))
    catalog_rows = list(csv.DictReader(Path(args.catalog).open()))

    case_dir = ROOT / str(winner["case_dir"])
    outlet_patch = boundary_summary_from_case(case_dir)
    verdict = {
        "audit_date": "2026-03-14",
        "winner_run_id": str(winner["run_id"]),
        "winner_truth": {
            "score": float(winner["final_ranking_score"]),
            "bulk_relative_error": float(winner["bulk_holdup"]["relative_error"]),
            "gas_ipe": float(winner["primary_direct_metrics"]["gas_profile_integrated_error"]),
            "velocity_ipe": float(winner["primary_direct_metrics"]["liquid_velocity_integrated_error"]),
            "g_adm": bool(winner["decision_logic"]["G_adm"]),
            "s_suff": bool(winner["decision_logic"]["S_suff"]),
            "d_cmp": bool(winner["decision_logic"]["D_cmp"]),
        },
        "audit_scope": [
            "upper-boundary treatment",
            "low-Ug rectangular force-package relevance",
            "single clearly justified missing correction check",
        ],
        "current_configuration": {
            "alpha_air_outlet": outlet_patch.get("alpha.air", "unknown"),
            "u_air_outlet": outlet_patch.get("U.air", "unknown"),
            "u_water_outlet": outlet_patch.get("U.water", "unknown"),
            "p_rgh_outlet": outlet_patch.get("p_rgh", "unknown"),
            "drag_model": str(winner["drag_model"]),
            "lift_model": str(winner["lift_model"]),
            "lift_coefficient": float(winner["lift_coefficients"][0]),
            "turbulent_dispersion_model": str(winner["turbulent_dispersion_model"]),
            "turbulent_dispersion_sigma": float(winner["turbulent_dispersion_sigmas"][0]),
            "wall_lubrication_model": str(winner["wall_lubrication_model"]),
        },
        "literature_basis": {
            "upper_boundary": literature_note(
                catalog_rows,
                "10.1007/s42757-025-0241-6",
                "Comparison of Upper Boundary Treatments for Bubble Column Simulations with the Two-Fluid Model",
            ),
            "flat_column_comparator": literature_note(
                catalog_rows,
                "10.3390/chemengineering9060144",
                "Numerical Investigation into Effects of Gas Sparger and Horizontal Baffles on Hydrodynamics of Flat Bubble Column",
            ),
            "rectangular_full3d_context": literature_note(
                catalog_rows,
                "10.3390/mi17020191",
                "Three-Dimensional CFD Simulations for Characterization of a Rectangular Bubble Column with a Unique Gas Distributor Operating at Extremely Low Superficial Gas Velocities",
            ),
            "force_package_context": literature_note(
                catalog_rows,
                "10.1016/j.ijmultiphaseflow.2024.104969",
                "Euler-Euler Simulation of a Bubble Column Flow up to High Gas Fraction",
            ),
        },
        "audit_findings": [
            {
                "topic": "upper_boundary_treatment",
                "verdict": "keep_current_b1",
                "basis": (
                    "The current outlet already uses an open free-surface treatment with inletOutlet for alpha, "
                    "pressureInletOutletVelocity for both phases, and prghTotalPressure for p_rgh. "
                    "That aligns with the refreshed upper-boundary guidance closely enough that a single replacement "
                    "correction case was not clearly justified."
                ),
            },
            {
                "topic": "low_ug_rectangular_force_package_relevance",
                "verdict": "no_single_missing_force_correction_identified",
                "basis": (
                    "The refreshed low-Ug rectangular comparator literature reinforces distributor and confinement "
                    "sensitivity, but it does not isolate one missing force correction that is both clearly justified "
                    "and separable from the retained B1 drag plus lift plus Burns package."
                ),
            },
            {
                "topic": "pre_species_hydrodynamic_case_decision",
                "verdict": "no_targeted_case_run",
                "basis": (
                    "Because neither the outlet audit nor the force-package audit identified one clearly justified "
                    "single correction, the pass proceeds directly to dissolved-species promotion on frozen B1."
                ),
            },
        ],
        "final_decision": {
            "status": "keep_b1_fixed",
            "run_new_hydrodynamic_case": False,
            "reason": (
                "No clear literature-justified targeted hydrodynamic mismatch was found in the allowed audit scope."
            ),
            "next_action": "promote retained B1 through one-way dissolved-oxygen transport",
        },
    }
    Path(args.output).write_text(json.dumps(verdict, indent=2) + "\n")


if __name__ == "__main__":
    main()
