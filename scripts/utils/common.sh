#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROJECT_ROOT

timestamp() {
    date '+%Y%m%d_%H%M%S'
}

activate_project_env() {
    cd "${PROJECT_ROOT}"
    source "${PROJECT_ROOT}/scripts/env.sh"
}

ensure_layout() {
    mkdir -p \
        "${PROJECT_ROOT}/scripts/utils" \
        "${PROJECT_ROOT}/config" \
        "${PROJECT_ROOT}/literature/papers" \
        "${PROJECT_ROOT}/literature/metadata" \
        "${PROJECT_ROOT}/literature/bib" \
        "${PROJECT_ROOT}/literature/extracted_data" \
        "${PROJECT_ROOT}/cases/tutorial_base" \
        "${PROJECT_ROOT}/cases/lowfi/base" \
        "${PROJECT_ROOT}/cases/lowfi/sweeps" \
        "${PROJECT_ROOT}/cases/lowfi/validation" \
        "${PROJECT_ROOT}/cases/novel/method_01" \
        "${PROJECT_ROOT}/cases/novel/method_02" \
        "${PROJECT_ROOT}/cases/novel/method_03" \
        "${PROJECT_ROOT}/cases/novel/retired" \
        "${PROJECT_ROOT}/cases/highfi/template" \
        "${PROJECT_ROOT}/cases/highfi/planned" \
        "${PROJECT_ROOT}/results/raw" \
        "${PROJECT_ROOT}/results/processed" \
        "${PROJECT_ROOT}/results/validation" \
        "${PROJECT_ROOT}/results/novel_methods" \
        "${PROJECT_ROOT}/results/sensitivity" \
        "${PROJECT_ROOT}/results/summaries" \
        "${PROJECT_ROOT}/figures" \
        "${PROJECT_ROOT}/tables" \
        "${PROJECT_ROOT}/logs" \
        "${PROJECT_ROOT}/report/sections" \
        "${PROJECT_ROOT}/report/figures" \
        "${PROJECT_ROOT}/report/tables" \
        "${PROJECT_ROOT}/report/bib" \
        "${PROJECT_ROOT}/report/build"
}

require_single_run_guard() {
    local pid_file="${PROJECT_ROOT}/logs/active_run.pid"
    if [[ -f "${pid_file}" ]]; then
        local existing_pid
        existing_pid="$(tr -d '[:space:]' < "${pid_file}")"
        if [[ -n "${existing_pid}" ]] && kill -0 "${existing_pid}" 2>/dev/null; then
            echo "Refusing to launch a second detached CFD process; active PID ${existing_pid} recorded in logs/active_run.pid." >&2
            return 1
        fi
        rm -f "${pid_file}"
    fi

    local line pid cwd
    while read -r pid _; do
        [[ -n "${pid}" ]] || continue
        cwd="$(pwdx "${pid}" 2>/dev/null | awk -F': ' 'NR==1 {print $2}')"
        if [[ "${cwd}" == "${PROJECT_ROOT}"* ]]; then
            echo "Detected an active CFD-related process already running in this project:" >&2
            ps -p "${pid}" -o pid,ppid,stat,etime,cmd >&2
            return 1
        fi
    done < <(ps -eo pid,cmd | awk '/foamRun|twoPhaseEulerFoam|multiphaseEuler/ && !/awk/ && !/bash -lc/ {print $1, $2}')
}

record_background_pid() {
    local pid="$1"
    printf '%s\n' "${pid}" > "${PROJECT_ROOT}/logs/active_run.pid"
}

clear_background_pid() {
    rm -f "${PROJECT_ROOT}/logs/active_run.pid"
}

reset_case_runtime_state() {
    local case_dir="$1"
    rm -rf "${case_dir}/postProcessing" "${case_dir}/VTK" "${case_dir}/constant/polyMesh"
    find "${case_dir}" -maxdepth 1 -mindepth 1 \
        \( -regex '.*/[0-9]+(\.[0-9]+)?' -o -regex '.*/[1-9][0-9]*' \) \
        -exec rm -rf {} +
    cp "${case_dir}/0/alpha.air.orig" "${case_dir}/0/alpha.air"
    cp "${case_dir}/0/alpha.water.orig" "${case_dir}/0/alpha.water"
}

copy_case_tree() {
    local source_case="$1"
    local target_case="$2"
    rm -rf "${target_case}"
    mkdir -p "$(dirname "${target_case}")"
    cp -r "${source_case}" "${target_case}"
}

write_run_manifest() {
    local manifest_path="$1"
    local payload_path="$2"
    python "${PROJECT_ROOT}/scripts/summarize_runs.py" \
        --manifest "${manifest_path}" \
        --payload "${payload_path}"
}
