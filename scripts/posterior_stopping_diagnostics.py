#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DIRECT_SCORE_WEIGHTS = {
    "gas_ipe": 0.45,
    "velocity_ipe": 0.55,
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def direct_score(run: dict[str, Any]) -> float:
    if isinstance(run.get("direct_score"), (int, float)):
        return float(run["direct_score"])
    return (
        DIRECT_SCORE_WEIGHTS["gas_ipe"] * float(run["gas_ipe"])
        + DIRECT_SCORE_WEIGHTS["velocity_ipe"] * float(run["velocity_ipe"])
    )


def compute_screening_support_concentration(posterior: dict[str, Any]) -> dict[str, Any]:
    confirmed_runs = [
        run
        for run in posterior.get("actual_runs", [])
        if run.get("admissible") and run.get("sufficient") and run.get("directly_comparable")
    ]
    if not confirmed_runs:
        return {"status": "fail", "reason": "No admissible confirmed runs were available for screening support."}
    raw_weights = [float(run.get("posterior_weight", math.exp(-float(run["final_ranking_score"])))) for run in confirmed_runs]
    total = sum(raw_weights)
    if total <= 0.0:
        weights = [1.0 / len(raw_weights)] * len(raw_weights)
    else:
        weights = [weight / total for weight in raw_weights]
    top_weight = max(weights)
    entropy = -sum(weight * math.log(weight) for weight in weights if weight > 0.0)
    effective_count = math.exp(entropy)
    max_entropy = math.log(max(len(weights), 1))
    normalized_entropy = entropy / max(max_entropy, 1.0e-12)
    status = "weak" if top_weight < 0.55 and normalized_entropy > 0.65 else "moderate" if top_weight < 0.75 else "strong"
    return {
        "status": status,
        "candidate_count": len(weights),
        "top_weight": top_weight,
        "normalized_entropy": normalized_entropy,
        "effective_candidate_count": effective_count,
        "rule": "This is a screening-support concentration diagnostic only. Weak concentration means the confirmed expensive-stage evidence is still spread across several candidates and must not be described as a converged hierarchical posterior.",
    }


def compute_predictive_improvement(posterior: dict[str, Any]) -> dict[str, Any]:
    reference = dict(posterior.get("posterior", {}).get("reference_winner", {}))
    actual_runs = list(posterior.get("actual_runs", []))
    pool = [
        run
        for run in actual_runs
        if run.get("admissible") and run.get("sufficient") and run.get("directly_comparable")
    ]
    if not reference or not pool:
        return {"status": "fail", "reason": "Missing reference or admissible actual pool."}
    best = min(pool, key=lambda run: float(run["final_ranking_score"]))
    direct_reference = direct_score(reference)
    direct_best = direct_score(best)
    metrics = {
        "bulk_relative_error": float(best["bulk_relative_error"]) < float(reference["bulk_relative_error"]),
        "gas_ipe": float(best["gas_ipe"]) < float(reference["gas_ipe"]),
        "velocity_ipe": float(best["velocity_ipe"]) < float(reference["velocity_ipe"]),
        "final_ranking_score": float(best["final_ranking_score"]) < float(reference["final_ranking_score"]),
        "direct_score": direct_best < direct_reference,
    }
    improved_primary_direct = sum(metrics[name] for name in ("gas_ipe", "velocity_ipe"))
    status = "pass" if metrics["final_ranking_score"] and metrics["direct_score"] and improved_primary_direct >= 1 else "fail"
    return {
        "status": status,
        "reference_run_id": reference.get("run_id"),
        "best_run_id": best.get("run_id"),
        "reference_direct_score": direct_reference,
        "best_direct_score": direct_best,
        "improvements": metrics,
        "rule": "A sequential update counts as a score improvement if the best confirmed candidate lowers the direct score and final ranking score while improving at least one primary direct observable. Bulk holdup remains a capped secondary correlation layer and does not justify claims of monotone improvement across every direct observable.",
    }


def compute_plateau(posterior: dict[str, Any]) -> dict[str, Any]:
    actual_runs = [
        run
        for run in posterior.get("actual_runs", [])
        if run.get("admissible") and run.get("sufficient") and run.get("directly_comparable")
    ]
    if len(actual_runs) < 2:
        return {"status": "fail", "reason": "Need at least two admissible confirmed candidates to assess plateau."}
    best_index, best_run = min(
        enumerate(actual_runs),
        key=lambda item: float(item[1]["final_ranking_score"]),
    )
    later_runs = actual_runs[best_index + 1 :]
    if not later_runs:
        return {
            "status": "pass",
            "best_run_id": best_run.get("run_id"),
            "rule": "No later admissible confirmation was available after the current best run.",
            "later_runs": [],
        }
    threshold_score = 0.05
    threshold_direct = 0.03
    best_direct = direct_score(best_run)
    later_summary = []
    for run in later_runs:
        score_gain = float(best_run["final_ranking_score"]) - float(run["final_ranking_score"])
        direct_gain = best_direct - direct_score(run)
        later_summary.append(
            {
                "run_id": run.get("run_id"),
                "score_gain_vs_best": score_gain,
                "direct_gain_vs_best": direct_gain,
                "plateau_holds": score_gain < threshold_score and direct_gain < threshold_direct,
            }
        )
    plateau_holds = all(item["plateau_holds"] for item in later_summary)
    return {
        "status": "pass" if plateau_holds else "fail",
        "best_run_id": best_run.get("run_id"),
        "score_threshold": threshold_score,
        "direct_threshold": threshold_direct,
        "later_runs": later_summary,
        "rule": "The expensive stage is considered plateaued when every later admissible confirmation fails to improve the best run by at least 0.05 in final score and 0.03 in direct score.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prescreener", required=True)
    parser.add_argument("--posterior", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    prescreener_path = Path(args.prescreener)
    posterior_path = Path(args.posterior)
    if not prescreener_path.is_absolute():
        prescreener_path = PROJECT_ROOT / prescreener_path
    if not posterior_path.is_absolute():
        posterior_path = PROJECT_ROOT / posterior_path

    prescreener = load_json(prescreener_path)
    posterior = load_json(posterior_path)
    concentration = compute_screening_support_concentration(posterior)
    predictive = compute_predictive_improvement(posterior)
    plateau = compute_plateau(posterior)
    overall_stop = predictive.get("status") == "pass" and plateau.get("status") == "pass"
    payload = {
        "method_family": posterior.get("method_family"),
        "reference_run_id": predictive.get("reference_run_id"),
        "best_run_id": predictive.get("best_run_id"),
        "screening_support_concentration": concentration,
        "posterior_predictive_improvement": predictive,
        "direct_score_plateau": plateau,
        "overall_recommendation": {
            "stop_current_expensive_stage": overall_stop,
            "status": "pass" if overall_stop else "continue",
            "message": (
                "Current expensive-stage evidence supports stopping for this screening family: the best confirmed run improves the retained score, "
                "and later admissible confirmations do not add material benefit on the audited basis."
                if overall_stop
                else "Current expensive-stage evidence does not yet justify a stopping recommendation."
            ),
            "claim_boundary": (
                "This is a stopping decision for a screening-stage discrepancy-aware support summary, not a claim of posterior convergence or hierarchical-Bayesian maturity."
            ),
        },
    }
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
