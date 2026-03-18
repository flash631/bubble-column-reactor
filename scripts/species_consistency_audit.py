#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def samt_summary(payload: dict[str, Any]) -> dict[str, Any]:
    model = payload["new_model_reference"]
    return {
        "route_id": str(payload["method_id"]),
        "route_class": "postprocessed precursor",
        "intrinsic_kLa_s_inv": float(model["intrinsic_kLa_s_inv"]),
        "audited_effective_kLa_s_inv": float(model["effective_kLa_s_inv"]),
        "effective_definition": (
            "sectionwise intrinsic transfer reduced by the built-in axial-dispersion emulator on frozen retained hydrodynamics"
        ),
        "curve_fit_effective_kLa_s_inv": None,
        "effective_to_intrinsic_ratio": float(model["effective_to_intrinsic_ratio"]),
        "terminal_uptake_fraction": None,
        "terminal_mean_Y_O2_gas": None,
        "mass_balance_closure_fraction": None,
        "gas_depletion_treatment": "not solved; fixed saturation surrogate only",
        "axial_dispersion_treatment": "explicit liquid/gas emulator in postprocessing",
        "interfacial_area_basis": "PBM group holdups and sectionwise d32 on retained B1",
        "hard_reading": "useful precursor, but not directly comparable to coupled species routes without a definition note",
        "issue_type": "definition_mismatch_if_used_as_a_direct_coupled_route_comparator",
    }


def doset_summary(payload: dict[str, Any]) -> dict[str, Any]:
    confirmation = payload["confirmation"]
    return {
        "route_id": str(payload["method_id"]),
        "route_class": "one-way dissolved-species continuation",
        "intrinsic_kLa_s_inv": float(confirmation["mean_intrinsic_kLa_s_inv"]),
        "audited_effective_kLa_s_inv": float(confirmation["fitted_effective_kLa_s_inv"]),
        "effective_definition": (
            "driving-force-integrated apparent transfer coefficient on the one-way dissolved-oxygen solve with fixed saturation"
        ),
        "curve_fit_effective_kLa_s_inv": float(confirmation.get("curve_fit_effective_kLa_s_inv", confirmation["fitted_effective_kLa_s_inv"])),
        "effective_to_intrinsic_ratio": float(confirmation["fitted_effective_to_intrinsic_ratio"]),
        "terminal_uptake_fraction": float(confirmation["mean_terminal_uptake_fraction"]),
        "terminal_mean_Y_O2_gas": None,
        "mass_balance_closure_fraction": None,
        "gas_depletion_treatment": "not solved; one-way fixed-saturation continuation",
        "axial_dispersion_treatment": "explicit liquid axial dispersion in the transport solve",
        "interfacial_area_basis": "PBM-derived interfacial area and shape-aware intrinsic transfer field",
        "hard_reading": "positive transport-side continuation, but still physically aggressive because the effective-to-intrinsic ratio stays close to unity.",
        "issue_type": "physically_explainable_but_still_weak_result",
    }


def dox_summary(payload: dict[str, Any]) -> dict[str, Any]:
    confirmation = payload["confirmation"]
    closure = float(confirmation["o2_mass_balance_closure_fraction"])
    return {
        "route_id": str(payload["method_id"]),
        "route_class": "near-coupled dissolved-species continuation",
        "intrinsic_kLa_s_inv": float(confirmation["mean_intrinsic_kLa_s_inv"]),
        "audited_effective_kLa_s_inv": float(confirmation["fitted_effective_kLa_s_inv"]),
        "effective_definition": (
            "driving-force-integrated apparent transfer coefficient on the near-coupled liquid-plus-gas transport solve"
        ),
        "curve_fit_effective_kLa_s_inv": float(confirmation.get("curve_fit_effective_kLa_s_inv", confirmation["fitted_effective_kLa_s_inv"])),
        "effective_to_intrinsic_ratio": float(confirmation["fitted_effective_to_intrinsic_ratio"]),
        "terminal_uptake_fraction": float(confirmation["mean_terminal_uptake_fraction"]),
        "terminal_mean_Y_O2_gas": float(confirmation["mean_terminal_Y_O2_gas"]),
        "mass_balance_closure_fraction": closure,
        "gas_depletion_treatment": "explicit transient gas-side Y_O2 transport with depletion",
        "axial_dispersion_treatment": "explicit liquid and gas axial dispersion in the near-coupled solve",
        "interfacial_area_basis": "PBM-derived d20/d32/d43 and interfacial area on frozen retained hydrodynamics",
        "hard_reading": (
            "the earlier zero-closure value was a postprocessing bug, but the repaired audit now shows a genuine near-unity "
            "oxygen mass-balance failure, so the route is mechanistically richer yet still not numerically trustworthy."
        ),
        "issue_type": "postprocessing_bug_fixed_but_remaining_numerical_or_definition_failure",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samt-axd",
        default=str(ROOT / "results" / "processed" / "hburcapa_tpbm_b1_samt_axd.json"),
    )
    parser.add_argument(
        "--doset1w",
        default=str(ROOT / "results" / "processed" / "hburcapa_tpbm_b1_doset1w.json"),
    )
    parser.add_argument(
        "--dox-cpl",
        default=str(ROOT / "results" / "processed" / "hburcapa_tpbm_b1_dox_cpl.json"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "results" / "processed" / "species_consistency_audit.json"),
    )
    args = parser.parse_args()

    samt = load_json(Path(args.samt_axd))
    doset = load_json(Path(args.doset1w))
    dox = load_json(Path(args.dox_cpl))

    samt_info = samt_summary(samt)
    doset_info = doset_summary(doset)
    dox_info = dox_summary(dox)

    payload = {
        "audit_scope": "hard species-route value consistency repair across SAMT-AXD, DOSET-1W, and DOX-CPL",
        "winner_hydrodynamic_basis": str(doset["winner_run_id"]),
        "routes": {
            "SAMT-AXD": samt_info,
            "DOSET-1W": doset_info,
            "DOX-CPL": dox_info,
        },
        "cross_route_comparability": {
            "audited_effective_definition": "driving-force-aware apparent transfer coefficient",
            "same_definition_for_DOSET_and_DOX": True,
            "SAMT_requires_footnote": True,
            "reason": (
                "SAMT-AXD is a postprocessed emulator, while DOSET-1W and DOX-CPL are transport solves. "
                "Their audited effective values can still be compared only when the definition note is kept explicit."
            ),
        },
        "hard_findings": [
            {
                "finding": "The earlier DOX-CPL zero mass-balance closure was a postprocessing bug.",
                "classification": "postprocessing_bug",
            },
            {
                "finding": "Once that bug is repaired, DOX-CPL still shows a near-unity oxygen mass-balance failure.",
                "classification": "real_numerical_or_definition_failure",
            },
            {
                "finding": "DOSET-1W remains the last clear positive species result, but its effective-to-intrinsic ratio is still physically aggressive.",
                "classification": "physically_explainable_but_still_weak_result",
            },
            {
                "finding": "SAMT-AXD remains valuable as a precursor, but it is definition-mismatched if reported as a fully comparable coupled species route.",
                "classification": "definition_mismatch",
            },
        ],
        "current_positive_result": {
            "route_id": "HB-URCAPA-TPBM-DOSET-1W",
            "reason": (
                "It remains the strongest auditable species continuation after the DOX-CPL closure bug repair because it keeps a "
                "consistent apparent transfer coefficient and avoids the near-unity mass-balance failure now exposed in DOX-CPL."
            ),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
