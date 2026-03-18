#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env
ensure_layout

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git init >/dev/null
fi

if [[ ! -f "${PROJECT_ROOT}/cases/tutorial_base/system/controlDict" ]]; then
    cp -r "${FOAM_TUTORIALS}/multiphaseEuler/bubbleColumnLaminar/." "${PROJECT_ROOT}/cases/tutorial_base/"
fi

if [[ ! -f "${PROJECT_ROOT}/cases/lowfi/base/system/controlDict" ]]; then
    cp -r "${FOAM_TUTORIALS}/multiphaseEuler/bubbleColumnLaminar/." "${PROJECT_ROOT}/cases/lowfi/base/"
fi

mkdir -p "${PROJECT_ROOT}/logs/bootstrap_$(timestamp)"
python "${PROJECT_ROOT}/scripts/utils/system_info.py" \
    --output "${PROJECT_ROOT}/logs/system_info.json"
