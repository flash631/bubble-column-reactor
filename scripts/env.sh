#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export ZSH_NAME="${ZSH_NAME-}"

if [[ -n "${BCR_PYTHON_ACTIVATE:-}" ]]; then
    source "${BCR_PYTHON_ACTIVATE}"
elif [[ -z "${VIRTUAL_ENV:-}" ]] && ! command -v python >/dev/null 2>&1; then
    echo "Activate a Python environment first or set BCR_PYTHON_ACTIVATE." >&2
    return 1 2>/dev/null || exit 1
fi

if [[ -n "${BCR_OPENFOAM_BASHRC:-}" ]]; then
    . "${BCR_OPENFOAM_BASHRC}"
elif [[ -z "${WM_PROJECT_DIR:-}" ]]; then
    echo "Source your OpenFOAM environment first or set BCR_OPENFOAM_BASHRC." >&2
    return 1 2>/dev/null || exit 1
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
