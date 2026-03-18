#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_rg(pattern: str, roots: list[Path]) -> list[str]:
    existing = [str(root) for root in roots if root.exists()]
    if not existing:
        return []
    completed = subprocess.run(
        ["rg", "-n", "--no-heading", pattern, *existing],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return [line for line in completed.stdout.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--foam-root", default=os.environ.get("WM_PROJECT_DIR"))
    args = parser.parse_args()

    if not args.foam_root:
        raise SystemExit("OpenFOAM root not found. Source OpenFOAM first or pass --foam-root.")

    foam_root = Path(args.foam_root)
    apps = foam_root / "applications"
    src = foam_root / "src"
    tutorials = foam_root / "tutorials"

    payload = {
        "foam_root": str(foam_root),
        "population_balance_boundary_support": {
            "distribution_size_group_hits": run_rg("distributionSizeGroup", [src, tutorials]),
            "population_balance_set_size_distribution_hits": run_rg("populationBalanceSetSizeDistribution", [src, tutorials]),
        },
        "coupled_scalar_capability": {
            "bubble_column_tutorial_dirs": [
                str(path.relative_to(foam_root))
                for path in sorted(tutorials.glob("multiphaseEuler/bubbleColumn*"))
            ],
            "henry_model_hits": run_rg("interfaceCompositionModels/.*/Henry|Henry", [src, tutorials]),
            "phase_change_hits": run_rg("massDiffusionLimitedPhaseChange", [src, tutorials]),
        },
        "project_local_drag_library": {
            "library_name": "liblocalContaminationDrag.so",
            "library_search_hint": "$FOAM_USER_LIBBIN/liblocalContaminationDrag.so",
            "source_tree_present": (PROJECT_ROOT / "src" / "localContaminationDrag").exists(),
        },
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
