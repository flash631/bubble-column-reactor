#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env

REPORT_DIR="${PROJECT_ROOT}/report"
BUILD_DIR="${REPORT_DIR}/build"
mkdir -p "${BUILD_DIR}"

cd "${REPORT_DIR}"
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" main.tex >/dev/null
(
    cd "${BUILD_DIR}"
    BIBINPUTS="${REPORT_DIR}:${BIBINPUTS-}" bibtex main >/dev/null
)
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" main.tex >/dev/null

if grep -E "Warning|Overfull|Underfull|Undefined" "${BUILD_DIR}/main.log" >/dev/null; then
    grep -E "Warning|Overfull|Underfull|Undefined" "${BUILD_DIR}/main.log"
    exit 1
fi

rm -rf "${BUILD_DIR}/visual_check"

python "${PROJECT_ROOT}/scripts/visual_check.py" \
    --pdf "${BUILD_DIR}/main.pdf" \
    --output-dir "${BUILD_DIR}/visual_check"

python - <<'PY' "${BUILD_DIR}/visual_check/visual_check.json"
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text())
if payload.get("status") != "ok":
    pages = ", ".join(str(item["page_number"]) for item in payload.get("flagged_pages", []))
    raise SystemExit(f"Visual-check issues detected on page(s): {pages}")
PY
