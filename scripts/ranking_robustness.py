#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def ranked_direct_case(case: dict[str, Any]) -> bool:
    return (
        bool(case.get("feasibility_gate", {}).get("admissible", False))
        and bool(case.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False))
        and bool(case.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False))
    )


def metric(case: dict[str, Any], key: str) -> float:
    return float(case["primary_direct_metrics"][key])


def case_score(case: dict[str, Any], weights: dict[str, float], omitted: set[str] | None = None) -> float:
    omitted = omitted or set()
    gas_ipe = 0.0 if "gas_profile" in omitted else metric(case, "gas_profile_integrated_error")
    vel_ipe = 0.0 if "liquid_velocity" in omitted else metric(case, "liquid_velocity_integrated_error")
    gas_unc = 0.0 if "gas_profile" in omitted else metric(case, "gas_profile_uncertainty_scaled_error")
    vel_unc = 0.0 if "liquid_velocity" in omitted else metric(case, "liquid_velocity_uncertainty_scaled_error")
    bulk_unc = 0.0 if "bulk_holdup" in omitted else float(case["bulk_holdup"]["uncertainty_scaled_error"])

    pressure_anchor = case["dynamic_observables"]["anchor"]
    if "pressure" in omitted or not case.get("feasibility_gate", {}).get("pressure_usable", False):
        pressure_raw = 0.0
    else:
        pressure_raw = (
            weights["pressure_unc"] * float(pressure_anchor["pressure_uncertainty_scaled_error"])
            + weights["pressure_freq"] * float(pressure_anchor["frequency_consistency_error"])
            + weights["pressure_corr"] * float(pressure_anchor["pressure_plume_correlation_penalty"])
            + weights["pressure_sym"] * float(pressure_anchor["pressure_symmetry_error"])
        )

    direct = (
        weights["gas"] * gas_ipe
        + weights["velocity"] * vel_ipe
        + weights["gas_unc"] * gas_unc
        + weights["velocity_unc"] * vel_unc
    )
    bulk_secondary = min(weights["bulk"] * bulk_unc, weights["bulk_cap"] * direct)
    pressure_secondary = min(pressure_raw, weights["pressure_cap"] * direct)

    quality = (
        weights["stationarity"] * abs(float(case["stationarity"]["relative_drift"]))
        + weights["startup"] * float(case["startup_metrics"]["penalty"])
        + weights["courant"] * float(case["quality"]["courant_penalty"])
        + weights["runtime"] * float(case["quality"]["runtime_penalty"])
        + float(case["quality"]["boundedness_penalty"])
    )
    conditioning = (
        float(case["regime_conditioning"]["structural_risk_penalty"])
        + float(case["regime_conditioning"]["regime_penalty"])
    )
    return direct + bulk_secondary + pressure_secondary + quality + conditioning


def random_weight_sample(rng: random.Random) -> dict[str, float]:
    gas_scale = rng.uniform(0.75, 1.25)
    velocity_scale = rng.uniform(0.75, 1.25)
    direct_total = gas_scale * 0.45 + velocity_scale * 0.55
    gas = gas_scale * 0.45 / direct_total
    velocity = velocity_scale * 0.55 / direct_total
    uncertainty_total = 0.20 * rng.uniform(0.8, 1.2)
    return {
        "gas": gas,
        "velocity": velocity,
        "gas_unc": uncertainty_total * gas,
        "velocity_unc": uncertainty_total * velocity,
        "bulk": 0.10 * rng.uniform(0.75, 1.25),
        "bulk_cap": rng.uniform(0.05, 0.15),
        "pressure_unc": 0.12 * rng.uniform(0.75, 1.25),
        "pressure_freq": 0.08 * rng.uniform(0.75, 1.25),
        "pressure_corr": 0.06 * rng.uniform(0.75, 1.25),
        "pressure_sym": 0.02 * rng.uniform(0.75, 1.25),
        "pressure_cap": rng.uniform(0.05, 0.15),
        "stationarity": 0.03 * rng.uniform(0.75, 1.25),
        "startup": 0.03 * rng.uniform(0.75, 1.25),
        "courant": 0.02 * rng.uniform(0.75, 1.25),
        "runtime": 0.02 * rng.uniform(0.75, 1.25),
    }


def sorted_scores(cases: list[dict[str, Any]], weights: dict[str, float], omitted: set[str] | None = None) -> list[dict[str, Any]]:
    rows = [
        {
            "run_id": str(case["run_id"]),
            "score": case_score(case, weights, omitted=omitted),
            "bulk_relative_error": float(case["bulk_holdup"]["relative_error"]),
            "gas_ipe": metric(case, "gas_profile_integrated_error"),
            "velocity_ipe": metric(case, "liquid_velocity_integrated_error"),
        }
        for case in cases
    ]
    return sorted(rows, key=lambda item: item["score"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260313)
    parser.add_argument("--candidates", nargs="+", required=True)
    args = parser.parse_args()

    cases = [load_json(Path(path)) for path in args.candidates]
    pool = [case for case in cases if ranked_direct_case(case)]
    if not pool:
        raise RuntimeError("No admissible directly comparable sample-sufficient candidates were provided.")

    winner_run_id = str(load_json(Path(args.winner))["run_id"])
    rng = random.Random(args.seed)
    win_counts: dict[str, int] = {str(case["run_id"]): 0 for case in pool}

    for _ in range(args.samples):
        weights = random_weight_sample(rng)
        best = sorted_scores(pool, weights)[0]
        win_counts[best["run_id"]] += 1

    leave_one_out = {}
    for label, omitted in {
        "omit_gas_profile": {"gas_profile"},
        "omit_liquid_velocity": {"liquid_velocity"},
        "omit_bulk_holdup": {"bulk_holdup"},
        "omit_pressure": {"pressure"},
    }.items():
        baseline_weights = {
            "gas": 0.45,
            "velocity": 0.55,
            "gas_unc": 0.10,
            "velocity_unc": 0.10,
            "bulk": 0.10,
            "bulk_cap": 0.10,
            "pressure_unc": 0.12,
            "pressure_freq": 0.08,
            "pressure_corr": 0.06,
            "pressure_sym": 0.02,
            "pressure_cap": 0.10,
            "stationarity": 0.03,
            "startup": 0.03,
            "courant": 0.02,
            "runtime": 0.02,
        }
        ranking = sorted_scores(pool, baseline_weights, omitted=omitted)
        leave_one_out[label] = {
            "omitted_observable": label,
            "winner_run_id": ranking[0]["run_id"],
            "ranking": ranking,
            "retained_winner_rank": next(
                index + 1 for index, row in enumerate(ranking) if row["run_id"] == winner_run_id
            ),
        }

    payload = {
        "winner_run_id": winner_run_id,
        "candidate_pool": [str(case["run_id"]) for case in pool],
        "sample_count": args.samples,
        "weight_robustness": {
            "winner_frequency": {
                run_id: {
                    "wins": wins,
                    "fraction": wins / max(args.samples, 1),
                }
                for run_id, wins in sorted(win_counts.items(), key=lambda item: item[1], reverse=True)
            },
            "retained_winner_stability_fraction": win_counts.get(winner_run_id, 0) / max(args.samples, 1),
        },
        "leave_one_observable_out": leave_one_out,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
