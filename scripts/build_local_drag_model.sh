#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env

cd "${PROJECT_ROOT}/src/localContaminationDrag"
wmake libso
