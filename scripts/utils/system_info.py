#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
from datetime import datetime
from pathlib import Path


TABLES = [
    "phaseModel",
    "dragModel",
    "liftModel",
    "virtualMassModel",
    "wallLubricationModel",
    "turbulentDispersionModel",
    "diameterModel",
    "coalescenceModel",
    "breakupModel",
]


def run_text(cmd: list[str]) -> str:
    try:
        out = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return ""
    text = (out.stdout or "") + (out.stderr or "")
    return text.strip()


def parse_table(output: str) -> list[str]:
    entries: list[str] = []
    for line in output.splitlines():
        line = line.rstrip()
        if not line or line.startswith("Contents of table"):
            continue
        parts = line.split()
        if parts:
            entries.append(parts[0])
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    foam_app = Path(os.environ.get("FOAM_APP", ""))
    modules = []
    if foam_app.exists():
        module_root = foam_app / "modules"
        if module_root.exists():
            modules = sorted(p.name for p in module_root.iterdir() if p.is_dir())

    solver_tables = {}
    for table in TABLES:
        solver_tables[table] = parse_table(run_text(["foamToC", "-table", table]))

    payload = {
        "captured_at": datetime.now().astimezone().isoformat(),
        "hostname": socket.gethostname(),
        "uname": platform.uname()._asdict(),
        "python_version": platform.python_version(),
        "python_executable": shutil.which("python"),
        "pip_freeze": run_text(["python", "-m", "pip", "freeze"]).splitlines(),
        "openfoam": {
            "project": os.environ.get("WM_PROJECT"),
            "version": os.environ.get("WM_PROJECT_VERSION"),
            "foam_inst_dir": os.environ.get("FOAM_INST_DIR"),
            "foam_app": os.environ.get("FOAM_APP"),
            "foam_tutorials": os.environ.get("FOAM_TUTORIALS"),
            "foam_src": os.environ.get("FOAM_SRC"),
            "activation_hint": (
                "Source your OpenFOAM bashrc before running the workflow, or set "
                "BCR_OPENFOAM_BASHRC for the helper scripts."
            ),
            "startup_note": (
                "OpenFOAM 13 bashrc references ZSH_NAME and therefore requires "
                "the shell variable to be seeded before strict nounset mode."
            ),
            "twoPhaseEulerFoam": shutil.which("twoPhaseEulerFoam"),
            "foamRun": shutil.which("foamRun"),
            "foamRun_help": run_text(["foamRun", "-help"]).splitlines(),
            "available_modules": modules,
            "model_tables": solver_tables,
            "compatibility_decision": {
                "selected_solver_path": "foamRun -solver multiphaseEuler",
                "legacy_solver_available": bool(shutil.which("twoPhaseEulerFoam")),
                "reason": (
                    "The OpenFOAM 13 modular multiphaseEuler route is available, "
                    "matches the shipped bubble-column tutorials, and keeps the "
                    "workflow aligned with the current local installation."
                ),
                "pbm_available": "populationBalance" in modules,
                "lowfi_policy": (
                    "Keep the first-stage validation case monodisperse and reserve "
                    "population-balance tests for later if the baseline workflow is stable."
                ),
            },
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
