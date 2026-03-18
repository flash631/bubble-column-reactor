#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env
ensure_layout

TARGET_DIR="${PROJECT_ROOT}/cases/highfi/template"
copy_case_tree "${PROJECT_ROOT}/cases/lowfi/base" "${TARGET_DIR}"

python - <<'PY' "${TARGET_DIR}"
from pathlib import Path
import sys

case_dir = Path(sys.argv[1])
block_mesh = case_dir / "system" / "blockMeshDict"
block_mesh.write_text(
    block_mesh.read_text().replace("(25 75 1)", "(60 240 8)")
)

control = case_dir / "system" / "controlDict"
text = control.read_text()
text = text.replace("endTime         100;", "endTime         120;")
text = text.replace("writeInterval   1;", "writeInterval   10;")
control.write_text(text)
PY
