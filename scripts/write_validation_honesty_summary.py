#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sign_with_deadband(value: float, deadband: float) -> int:
    if abs(value) <= deadband:
        return 0
    return 1 if value > 0.0 else -1


def velocity_sign_metrics(profile: dict[str, Any]) -> dict[str, Any]:
    reference = np.asarray(profile["reference"], dtype=float)
    mean = np.asarray(profile["mean"], dtype=float)
    uncertainty = np.asarray(profile.get("uncertainty_total", np.zeros_like(reference)), dtype=float)
    deadband = np.maximum(uncertainty, 5.0e-4)

    comparable = 0
    matches = 0
    signs_reference = []
    signs_model = []
    for ref_value, model_value, band in zip(reference, mean, deadband):
        ref_sign = sign_with_deadband(float(ref_value), float(band))
        model_sign = sign_with_deadband(float(model_value), float(band))
        signs_reference.append(ref_sign)
        signs_model.append(model_sign)
        if ref_sign == 0:
            continue
        comparable += 1
        if ref_sign == model_sign:
            matches += 1

    centerline_index = int(np.argmin(np.abs(np.asarray(profile["reference_x_m"], dtype=float))))
    centerline_ref = sign_with_deadband(float(reference[centerline_index]), float(deadband[centerline_index]))
    centerline_model = sign_with_deadband(float(mean[centerline_index]), float(deadband[centerline_index]))
    centerline_consistent = centerline_ref == centerline_model if centerline_ref != 0 else abs(mean[centerline_index]) <= deadband[centerline_index]
    return {
        "sign_agreement_fraction": float(matches / comparable) if comparable else math.nan,
        "comparable_point_count": int(comparable),
        "centerline_reference_sign": int(centerline_ref),
        "centerline_model_sign": int(centerline_model),
        "centerline_sign_consistent": bool(centerline_consistent),
        "sign_sequence_reference": signs_reference,
        "sign_sequence_model": signs_model,
    }


def plane_summary(profile: dict[str, Any], family: str) -> dict[str, Any]:
    reference = np.asarray(profile["reference"], dtype=float)
    mean = np.asarray(profile["mean"], dtype=float)
    uncertainty = np.asarray(profile.get("uncertainty_total", np.zeros_like(reference)), dtype=float)
    coverage = float(np.mean(np.abs(mean - reference) <= np.maximum(uncertainty, 1.0e-6)))
    output = {
        "MAE": float(profile["MAE"]),
        "RMSE": float(profile["RMSE"]),
        "integrated_profile_error": float(profile["integrated_profile_error"]),
        "pointwise_coverage_fraction": coverage,
        "sample_count": int(profile["sample_count"]),
    }
    if family == "liquid_velocity":
        output.update(velocity_sign_metrics(profile))
    return output


def aggregate_family(planes: list[dict[str, Any]], include_sign: bool) -> dict[str, Any]:
    sample_total = max(sum(int(item["sample_count"]) for item in planes), 1)
    summary = {
        "MAE": float(sum(item["MAE"] * item["sample_count"] for item in planes) / sample_total),
        "RMSE": float(sum(item["RMSE"] * item["sample_count"] for item in planes) / sample_total),
        "integrated_profile_error": float(sum(item["integrated_profile_error"] for item in planes) / max(len(planes), 1)),
        "pointwise_coverage_fraction": float(sum(item["pointwise_coverage_fraction"] for item in planes) / max(len(planes), 1)),
    }
    if include_sign:
        comparable = sum(int(item["comparable_point_count"]) for item in planes)
        centerline_flags = [bool(item["centerline_sign_consistent"]) for item in planes]
        if comparable > 0:
            numerator = sum(float(item["sign_agreement_fraction"]) * int(item["comparable_point_count"]) for item in planes)
            summary["sign_agreement_fraction"] = float(numerator / comparable)
        else:
            summary["sign_agreement_fraction"] = math.nan
        summary["centerline_sign_consistency_fraction"] = float(sum(centerline_flags) / max(len(centerline_flags), 1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranked-analysis", required=True)
    parser.add_argument("--confirmation-analysis", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    ranked = load_json(Path(args.ranked_analysis))
    confirmation = load_json(Path(args.confirmation_analysis))

    gas_planes = [
        plane_summary(ranked["profiles"]["gas_holdup_z0p25"], "gas_holdup"),
        plane_summary(ranked["profiles"]["gas_holdup_z0p40"], "gas_holdup"),
    ]
    velocity_planes = [
        plane_summary(ranked["profiles"]["liquid_velocity_z0p25"], "liquid_velocity"),
        plane_summary(ranked["profiles"]["liquid_velocity_z0p40"], "liquid_velocity"),
    ]
    payload = {
        "run_id": str(ranked["run_id"]),
        "ranked_window": {
            "window_s": list(ranked["averaging_window_s"]),
            "stationarity": ranked["stationarity"],
            "window_sufficiency": ranked["window_sufficiency"],
        },
        "confirmation_window": {
            "window_s": list(confirmation["averaging_window_s"]),
            "stationarity": confirmation["stationarity"],
            "window_sufficiency": confirmation["window_sufficiency"],
        },
        "gas_holdup_profile": {
            "planes": {
                "z0p25": gas_planes[0],
                "z0p40": gas_planes[1],
            },
            "aggregate": aggregate_family(gas_planes, include_sign=False),
        },
        "liquid_velocity_profile": {
            "planes": {
                "z0p25": velocity_planes[0],
                "z0p40": velocity_planes[1],
            },
            "aggregate": aggregate_family(velocity_planes, include_sign=True),
        },
        "readout": {
            "gas_profile_pointwise_validation_strength": "weak" if aggregate_family(gas_planes, False)["pointwise_coverage_fraction"] < 0.25 else "mixed",
            "liquid_velocity_sign_reading": "mixed" if aggregate_family(velocity_planes, True)["sign_agreement_fraction"] < 0.9 else "stronger",
            "stationarity_reading": "ranked_window_passes_but_confirmation_window_not_rankable",
        },
    }
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
