#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env
ensure_layout
require_single_run_guard

RUN_PREFIX="${RUN_PREFIX:-pbm_smoke}"
END_TIME_S="${END_TIME_S:-0.05}"
WRITE_INTERVAL_S="${WRITE_INTERVAL_S:-0.05}"
DELTA_T_S="${DELTA_T_S:-1e-4}"
TARGET_MAX_CO="${TARGET_MAX_CO:-0.4}"
PBM_SMOKE_TUTORIAL="${PBM_SMOKE_TUTORIAL:-${FOAM_TUTORIALS:-}/multiphaseEuler/bubblePipe}"

RUN_ID="${RUN_PREFIX}_$(timestamp)"
CASE_DIR="${PROJECT_ROOT}/cases/novel/method_01/${RUN_ID}"
LOG_DIR="${PROJECT_ROOT}/logs/${RUN_ID}"
SUMMARY_PATH="${PROJECT_ROOT}/results/processed/${RUN_ID}_pbm_smoke.json"

mkdir -p "${LOG_DIR}"
rm -rf "${CASE_DIR}"
if [[ ! -d "${PBM_SMOKE_TUTORIAL}" ]]; then
    echo "PBM smoke tutorial source not found: ${PBM_SMOKE_TUTORIAL}" >&2
    echo "Set PBM_SMOKE_TUTORIAL or FOAM_TUTORIALS before running this script." >&2
    exit 1
fi
cp -r "${PBM_SMOKE_TUTORIAL}" "${CASE_DIR}"

python - <<'PY' "${CASE_DIR}" "${END_TIME_S}" "${WRITE_INTERVAL_S}" "${DELTA_T_S}" "${TARGET_MAX_CO}"
from pathlib import Path
import re
import sys

case_dir = Path(sys.argv[1])
end_time = sys.argv[2]
write_interval = sys.argv[3]
delta_t = sys.argv[4]
target_max_co = sys.argv[5]

control_dict = case_dir / "system" / "controlDict"
text = control_dict.read_text()
replacements = {
    r"endTime\s+[0-9.eE+-]+;": f"endTime         {end_time};",
    r"deltaT\s+[0-9.eE+-]+;": f"deltaT          {delta_t};",
    r"writeInterval\s+[0-9.eE+-]+;": f"writeInterval   {write_interval};",
    r"maxCo\s+[0-9.eE+-]+;": f"maxCo           {target_max_co};",
    r"maxDeltaT\s+[0-9.eE+-]+;": f"maxDeltaT       {delta_t};",
}
for pattern, replacement in replacements.items():
    text = re.sub(pattern, replacement, text)
control_dict.write_text(text)
PY

(
    cd "${CASE_DIR}"
    echo "Running blockMesh for ${RUN_ID}"
    blockMesh > "${LOG_DIR}/blockMesh.log" 2>&1
    echo "Running createZones for ${RUN_ID}"
    createZones > "${LOG_DIR}/createZones.log" 2>&1
    echo "Running PBM smoke foamRun for ${RUN_ID}"
    foamRun > "${LOG_DIR}/foamRun.log" 2>&1
)

python - <<'PY' "${CASE_DIR}" "${LOG_DIR}" "${SUMMARY_PATH}" "${RUN_ID}" "${PROJECT_ROOT}"
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

case_dir = Path(sys.argv[1])
log_dir = Path(sys.argv[2])
summary_path = Path(sys.argv[3])
run_id = sys.argv[4]
project_root = Path(sys.argv[5])

phase_properties = (case_dir / "constant" / "phaseProperties").read_text()
foam_log = (log_dir / "foamRun.log").read_text()
completed = "End" in foam_log and "FOAM FATAL" not in foam_log
max_courant = max(
    [float(value) for value in re.findall(r"Courant Number mean:\s+[0-9.eE+-]+\s+max:\s+([0-9.eE+-]+)", foam_log)] or [float("nan")]
)

summary = {
    "run_id": run_id,
    "case_dir": str(case_dir.relative_to(project_root)),
    "population_balance_enabled": "populationBalances" in phase_properties,
    "size_group_fields_present": sorted(path.name for path in (case_dir / "0").glob("f*.air*")),
    "completed": completed,
    "max_courant": max_courant,
    "log_path": str((log_dir / "foamRun.log").relative_to(project_root)),
    "verdict": "pbm_smoke_success" if completed else "pbm_smoke_failed",
}
summary_path.write_text(json.dumps(summary, indent=2))
print(summary_path)
PY

printf '%s\n' "${RUN_ID}"
