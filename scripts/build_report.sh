#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env

pick_latest_run() {
    local latest=""
    local candidate=""
    for candidate in "$@"; do
        [[ -f "${candidate}" ]] || continue
        [[ "${candidate}" == *_avg14_20_analysis.json ]] && continue
        latest="${candidate}"
    done
    if [[ -n "${latest}" ]]; then
        printf '%s\n' "${latest}"
    fi
}

BASELINE_ANALYSIS="${BASELINE_ANALYSIS:-${PROJECT_ROOT}/results/processed/baseline_iz_ramped_20260311_145348_analysis.json}"
IMPROVED_ANALYSIS="${IMPROVED_ANALYSIS:-${PROJECT_ROOT}/results/processed/pipaac_mono3_20260311_154408_analysis.json}"
SEED_WINNER_ANALYSIS="${SEED_WINNER_ANALYSIS:-${PROJECT_ROOT}/results/processed/urcapa_tpbm_dap_a4_20260312_103853_analysis.json}"
WINNER_ANALYSIS="${WINNER_ANALYSIS:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_20260312_123737_analysis.json}"
BAYES_ALT_ANALYSIS="${BAYES_ALT_ANALYSIS:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b2_20260312_124154_analysis.json}"
LATEST_THEORY_ANALYSIS="${LATEST_THEORY_ANALYSIS:-}"
if [[ -z "${LATEST_THEORY_ANALYSIS}" ]]; then
    LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/mgfc_tpbm_m1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/mgfc_tpbm_m2_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/rpmc2rp_l2_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/rpmc2rp_l1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/cafdfilt_tpbm_k2_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/cafdfilt_tpbm_k1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/ccibmorph_tpbm_j2_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/ccibmorph_tpbm_j1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/clmcd_tpbm_h2_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/clmcd_tpbm_h1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/fclbit_tpbm_g1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/tomi_tpbm_f2_20260312_224836_analysis.json)"
    [[ -z "${LATEST_THEORY_ANALYSIS}" ]] && LATEST_THEORY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/scbit_tpbm_e1_20260312_195516_analysis.json)"
fi
FIXED_POLY_ANALYSIS="${FIXED_POLY_ANALYSIS:-${PROJECT_ROOT}/results/processed/fixedpoly2_ramped_20260311_151642_analysis.json}"
QUASI3D_ANALYSIS="${QUASI3D_ANALYSIS:-${PROJECT_ROOT}/results/processed/hbspan3_tpbm_d1_20260312_151320_analysis.json}"
STRUCTURAL_CONFIRMATION_ANALYSIS="${STRUCTURAL_CONFIRMATION_ANALYSIS:-}"
if [[ -z "${STRUCTURAL_CONFIRMATION_ANALYSIS}" ]]; then
    STRUCTURAL_CONFIRMATION_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/hbspan4_tpbm_n1_*_analysis.json)"
fi
SIZEGROUP_ANALYSIS="${SIZEGROUP_ANALYSIS:-${PROJECT_ROOT}/results/processed/sizegroup_lit_20260311_174917_analysis.json}"
COMPARATOR_ANALYSIS="${COMPARATOR_ANALYSIS:-${PROJECT_ROOT}/results/processed/thin3d_cmp_lean_20260311_234538_analysis.json}"
RDMC_ANALYSIS="${RDMC_ANALYSIS:-${PROJECT_ROOT}/results/processed/urcapa_fb_rdmc_20260311_235435_analysis.json}"
POSTERIOR_MANIFEST="${POSTERIOR_MANIFEST:-${PROJECT_ROOT}/results/processed/retained_screening_posterior.json}"
PRESCREENER_MANIFEST="${PRESCREENER_MANIFEST:-${PROJECT_ROOT}/results/processed/retained_screening_prescreener.json}"
STOPPING_MANIFEST="${STOPPING_MANIFEST:-${PROJECT_ROOT}/results/processed/retained_screening_stopping.json}"
ROBUSTNESS_MANIFEST="${ROBUSTNESS_MANIFEST:-${PROJECT_ROOT}/results/processed/ranking_robustness.json}"
OPTION1_AUDIT="${OPTION1_AUDIT:-${PROJECT_ROOT}/results/processed/option1_morphology_audit.json}"
BULK_BIAS_DECOMPOSITION="${BULK_BIAS_DECOMPOSITION:-${PROJECT_ROOT}/results/processed/b1_bulk_bias_decomposition.json}"
GAS_COVERAGE_DIAGNOSTICS="${GAS_COVERAGE_DIAGNOSTICS:-${PROJECT_ROOT}/results/processed/b1_gas_profile_coverage.json}"
SAMT_AXD_OUTPUT="${SAMT_AXD_OUTPUT:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_samt_axd.json}"
DOSET1W_OUTPUT="${DOSET1W_OUTPUT:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_doset1w.json}"
DOSET1W_PREDICTION="${DOSET1W_PREDICTION:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_doset1w_prediction.json}"
DOSET1W_FIELDS="${DOSET1W_FIELDS:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_doset1w_field.csv}"
DOSET1W_ENVELOPE_FIELDS="${DOSET1W_ENVELOPE_FIELDS:-${PROJECT_ROOT}/results/processed/mgfc_tpbm_m1_doset1w_field.csv}"
DOSET1W_COMPARISON="${DOSET1W_COMPARISON:-${PROJECT_ROOT}/results/summaries/hburcapa_tpbm_b1_doset1w_vs_samt_axd_and_mgfc.json}"
VALIDATION_HONESTY_OUTPUT="${VALIDATION_HONESTY_OUTPUT:-${PROJECT_ROOT}/results/processed/b1_validation_honesty.json}"
DOX_CPL_OUTPUT="${DOX_CPL_OUTPUT:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_dox_cpl.json}"
DOX_CPL_PREDICTION="${DOX_CPL_PREDICTION:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_dox_cpl_prediction.json}"
DOX_CPL_FIELDS="${DOX_CPL_FIELDS:-${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_dox_cpl_field.csv}"
DOX_CPL_ENVELOPE_FIELDS="${DOX_CPL_ENVELOPE_FIELDS:-${PROJECT_ROOT}/results/processed/mgfc_tpbm_m1_dox_cpl_field.csv}"
DOX_CPL_COMPARISON="${DOX_CPL_COMPARISON:-${PROJECT_ROOT}/results/summaries/hburcapa_tpbm_b1_dox_cpl_vs_samt_axd_and_mgfc.json}"
SPECIES_AUDIT_OUTPUT="${SPECIES_AUDIT_OUTPUT:-${PROJECT_ROOT}/results/processed/species_consistency_audit.json}"
B1_TARGETED_HYDRO_AUDIT="${B1_TARGETED_HYDRO_AUDIT:-${PROJECT_ROOT}/results/processed/b1_targeted_hydrodynamic_audit.json}"
LATEST_THEORY_REFRESH="${LATEST_THEORY_REFRESH:-${PROJECT_ROOT}/results/processed/latest_theory_refresh.json}"
latest_theory_args=()
if [[ -n "${LATEST_THEORY_ANALYSIS}" ]]; then
    latest_theory_args=(--latest-theory "${LATEST_THEORY_ANALYSIS}")
fi
latest_theory_primary_args=()
LATEST_THEORY_PRIMARY_ANALYSIS="${LATEST_THEORY_PRIMARY_ANALYSIS:-}"
if [[ -z "${LATEST_THEORY_PRIMARY_ANALYSIS}" ]]; then
    LATEST_THEORY_PRIMARY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/mgfc_tpbm_m1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_PRIMARY_ANALYSIS}" ]] && LATEST_THEORY_PRIMARY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/rpmc2rp_l1_*_analysis.json)"
    [[ -z "${LATEST_THEORY_PRIMARY_ANALYSIS}" ]] && LATEST_THEORY_PRIMARY_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/cafdfilt_tpbm_k1_*_analysis.json)"
fi
if [[ -n "${LATEST_THEORY_PRIMARY_ANALYSIS}" ]]; then
    latest_theory_primary_args=(--latest-theory-primary "${LATEST_THEORY_PRIMARY_ANALYSIS}")
fi
latest_theory_fallback_args=()
LATEST_THEORY_FALLBACK_ANALYSIS="${LATEST_THEORY_FALLBACK_ANALYSIS:-}"
if [[ -z "${LATEST_THEORY_FALLBACK_ANALYSIS}" ]]; then
    LATEST_THEORY_FALLBACK_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/mgfc_tpbm_m2_*_analysis.json)"
    [[ -z "${LATEST_THEORY_FALLBACK_ANALYSIS}" ]] && LATEST_THEORY_FALLBACK_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/rpmc2rp_l2_*_analysis.json)"
    [[ -z "${LATEST_THEORY_FALLBACK_ANALYSIS}" ]] && LATEST_THEORY_FALLBACK_ANALYSIS="$(pick_latest_run "${PROJECT_ROOT}"/results/processed/cafdfilt_tpbm_k2_*_analysis.json)"
fi
if [[ -n "${LATEST_THEORY_FALLBACK_ANALYSIS}" && "${LATEST_THEORY_FALLBACK_ANALYSIS}" != "${LATEST_THEORY_ANALYSIS}" ]]; then
    latest_theory_fallback_args=(--latest-theory-fallback "${LATEST_THEORY_FALLBACK_ANALYSIS}")
fi
TRANSFER_ENVELOPE_ANALYSIS="${TRANSFER_ENVELOPE_ANALYSIS:-${LATEST_THEORY_PRIMARY_ANALYSIS:-}}"
transfer_envelope_args=()
if [[ -n "${TRANSFER_ENVELOPE_ANALYSIS}" && -f "${TRANSFER_ENVELOPE_ANALYSIS}" ]]; then
    transfer_envelope_args=(--transfer-envelope-analysis "${TRANSFER_ENVELOPE_ANALYSIS}")
fi

python "${PROJECT_ROOT}/scripts/refresh_literature_corpus.py"

python "${PROJECT_ROOT}/scripts/hburcapa_tpbm_search.py" \
    --winner-analysis "${SEED_WINNER_ANALYSIS}" \
    --historical-analyses \
        "${WINNER_ANALYSIS}" \
        "${BAYES_ALT_ANALYSIS}" \
        "${PROJECT_ROOT}/results/processed/hbdi_tpbm_c1_20260312_144447_analysis.json" \
        "${PROJECT_ROOT}/results/processed/hbdi_tpbm_c2_20260312_145708_analysis.json" \
    --output-prescreener "${PRESCREENER_MANIFEST}" \
    --output-posterior "${POSTERIOR_MANIFEST}"

python "${PROJECT_ROOT}/scripts/posterior_stopping_diagnostics.py" \
    --prescreener "${PRESCREENER_MANIFEST}" \
    --posterior "${POSTERIOR_MANIFEST}" \
    --output "${STOPPING_MANIFEST}"

mapfile -t robust_candidate_paths < <(
    find "${PROJECT_ROOT}/results/processed" -maxdepth 1 -type f -name '*_analysis.json' | sort
)

if [[ ${#robust_candidate_paths[@]} -eq 0 ]]; then
    echo "No processed analysis payloads were found for robustness recomputation." >&2
    exit 1
fi

python "${PROJECT_ROOT}/scripts/ranking_robustness.py" \
    --winner "${WINNER_ANALYSIS}" \
    --output "${ROBUSTNESS_MANIFEST}" \
    --candidates "${robust_candidate_paths[@]}"

python "${PROJECT_ROOT}/scripts/postprocess_screening_upgrade.py" \
    --winner-analysis "${WINNER_ANALYSIS}" \
    --mono-analysis "${IMPROVED_ANALYSIS}" \
    --tpbm-analysis "${SEED_WINNER_ANALYSIS}" \
    --force-analysis "${PROJECT_ROOT}/results/processed/tomi_tpbm_f2_20260312_224836_analysis.json" \
    --source-analysis "${PROJECT_ROOT}/results/processed/hbdi_tpbm_c1_20260312_144447_analysis.json" \
    --structural-analysis "${QUASI3D_ANALYSIS}" \
    --late-analysis "${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_20260312_123737_avg14_20_analysis.json" \
    --gas-comparison-analysis "${PROJECT_ROOT}/results/processed/cafdfilt_tpbm_k2_20260313_223023_analysis.json" \
    "${transfer_envelope_args[@]}" \
    --solver-capabilities "${PROJECT_ROOT}/results/audit/solver_capabilities.json" \
    --hzdr-readme "${PROJECT_ROOT}/literature/papers/2025_Multiphase_Cases_Repository_by_HZDR_for_OpenFOAM_Foundation_Software_README.txt" \
    --literature-matrix "${PROJECT_ROOT}/literature/review_matrix.csv" \
    --option1-output "${OPTION1_AUDIT}" \
    --bulk-output "${BULK_BIAS_DECOMPOSITION}" \
    --coverage-output "${GAS_COVERAGE_DIAGNOSTICS}" \
    --samt-output "${SAMT_AXD_OUTPUT}"

python "${PROJECT_ROOT}/scripts/write_b1_targeted_hydrodynamic_audit.py" \
    --winner-analysis "${WINNER_ANALYSIS}" \
    --catalog "${PROJECT_ROOT}/literature/metadata/literature_catalog.csv" \
    --output "${B1_TARGETED_HYDRO_AUDIT}"

python "${PROJECT_ROOT}/scripts/write_validation_honesty_summary.py" \
    --ranked-analysis "${WINNER_ANALYSIS}" \
    --confirmation-analysis "${PROJECT_ROOT}/results/processed/hburcapa_tpbm_b1_20260312_123737_avg14_20_analysis.json" \
    --output "${VALIDATION_HONESTY_OUTPUT}"

python "${PROJECT_ROOT}/scripts/run_doset_transport.py" \
    --winner-analysis "${WINNER_ANALYSIS}" \
    --challenger-analysis "${LATEST_THEORY_PRIMARY_ANALYSIS}" \
    --samt-axd "${SAMT_AXD_OUTPUT}" \
    --output-json "${DOSET1W_OUTPUT}" \
    --output-comparison "${DOSET1W_COMPARISON}" \
    --output-fields "${DOSET1W_FIELDS}" \
    --output-envelope-fields "${DOSET1W_ENVELOPE_FIELDS}" \
    --output-prediction "${DOSET1W_PREDICTION}"

python "${PROJECT_ROOT}/scripts/run_dox_cpl_transport.py" \
    --winner-analysis "${WINNER_ANALYSIS}" \
    --challenger-analysis "${LATEST_THEORY_PRIMARY_ANALYSIS}" \
    --samt-axd "${SAMT_AXD_OUTPUT}" \
    --output-json "${DOX_CPL_OUTPUT}" \
    --output-comparison "${DOX_CPL_COMPARISON}" \
    --output-fields "${DOX_CPL_FIELDS}" \
    --output-envelope-fields "${DOX_CPL_ENVELOPE_FIELDS}" \
    --output-prediction "${DOX_CPL_PREDICTION}"

python "${PROJECT_ROOT}/scripts/species_consistency_audit.py" \
    --samt-axd "${SAMT_AXD_OUTPUT}" \
    --doset1w "${DOSET1W_OUTPUT}" \
    --dox-cpl "${DOX_CPL_OUTPUT}" \
    --output "${SPECIES_AUDIT_OUTPUT}"

python "${PROJECT_ROOT}/scripts/write_latest_theory_refresh.py" \
    --catalog "${PROJECT_ROOT}/literature/metadata/literature_catalog.csv" \
    --winner-analysis "${WINNER_ANALYSIS}" \
    --structural-analysis "${STRUCTURAL_CONFIRMATION_ANALYSIS}" \
    --challenger-analysis "${LATEST_THEORY_PRIMARY_ANALYSIS}" \
    --species-route "${DOX_CPL_OUTPUT}" \
    --species-audit "${SPECIES_AUDIT_OUTPUT}" \
    --hydro-audit "${B1_TARGETED_HYDRO_AUDIT}" \
    --option1-audit "${OPTION1_AUDIT}" \
    --output "${LATEST_THEORY_REFRESH}"

python "${PROJECT_ROOT}/scripts/generate_figures.py" \
    --baseline "${BASELINE_ANALYSIS}" \
    --improved "${IMPROVED_ANALYSIS}" \
    --seed-winner "${SEED_WINNER_ANALYSIS}" \
    --winner "${WINNER_ANALYSIS}" \
    --bayes-alt "${BAYES_ALT_ANALYSIS}" \
    "${latest_theory_args[@]}" \
    --fixed-poly "${FIXED_POLY_ANALYSIS}" \
    --quasi3d "${QUASI3D_ANALYSIS}" \
    --structural-confirmation "${STRUCTURAL_CONFIRMATION_ANALYSIS}" \
    --sizegroup "${SIZEGROUP_ANALYSIS}" \
    --comparator "${COMPARATOR_ANALYSIS}" \
    --rdmc "${RDMC_ANALYSIS}" \
    --posterior "${POSTERIOR_MANIFEST}" \
    --robustness "${ROBUSTNESS_MANIFEST}" \
    --bulk-bias "${BULK_BIAS_DECOMPOSITION}" \
    --gas-coverage "${GAS_COVERAGE_DIAGNOSTICS}" \
    --validation-honesty "${VALIDATION_HONESTY_OUTPUT}" \
    --samt-axd "${SAMT_AXD_OUTPUT}" \
    --species-route "${DOX_CPL_OUTPUT}" \
    --option1-audit "${OPTION1_AUDIT}" \
    --output-dir "${PROJECT_ROOT}/figures" \
    --report-dir "${PROJECT_ROOT}/report/figures"

python "${PROJECT_ROOT}/scripts/generate_tables.py" \
    --baseline "${BASELINE_ANALYSIS}" \
    --improved "${IMPROVED_ANALYSIS}" \
    --seed-winner "${SEED_WINNER_ANALYSIS}" \
    --winner "${WINNER_ANALYSIS}" \
    --bayes-alt "${BAYES_ALT_ANALYSIS}" \
    "${latest_theory_args[@]}" \
    "${latest_theory_primary_args[@]}" \
    "${latest_theory_fallback_args[@]}" \
    --fixed-poly "${FIXED_POLY_ANALYSIS}" \
    --quasi3d "${QUASI3D_ANALYSIS}" \
    --structural-confirmation "${STRUCTURAL_CONFIRMATION_ANALYSIS}" \
    --sizegroup "${SIZEGROUP_ANALYSIS}" \
    --comparator "${COMPARATOR_ANALYSIS}" \
    --rdmc "${RDMC_ANALYSIS}" \
    --prescreener "${PRESCREENER_MANIFEST}" \
    --posterior "${POSTERIOR_MANIFEST}" \
    --stopping "${STOPPING_MANIFEST}" \
    --robustness "${ROBUSTNESS_MANIFEST}" \
    --option1-audit "${OPTION1_AUDIT}" \
    --bulk-bias "${BULK_BIAS_DECOMPOSITION}" \
    --gas-coverage "${GAS_COVERAGE_DIAGNOSTICS}" \
    --validation-honesty "${VALIDATION_HONESTY_OUTPUT}" \
    --samt-axd "${SAMT_AXD_OUTPUT}" \
    --species-route "${DOX_CPL_OUTPUT}" \
    --species-audit "${SPECIES_AUDIT_OUTPUT}" \
    --output-dir "${PROJECT_ROOT}/report/tables"

python "${PROJECT_ROOT}/scripts/generate_sensitivity_outputs.py" \
    --baseline "${PROJECT_ROOT}/results/processed/baseline_iz_ramped_20260311_145348_analysis.json" \
    --cases \
        "${PROJECT_ROOT}/results/processed/baseline_iz_ramped_20260311_145348_analysis.json" \
        "${PROJECT_ROOT}/results/processed/pipaac_mono3_20260311_154408_analysis.json" \
        "${PROJECT_ROOT}/results/processed/urcapa_tpbm_dap_a4_20260312_103853_analysis.json" \
        "${PROJECT_ROOT}/results/processed/sens_coarse_20260311_124242_analysis.json" \
        "${PROJECT_ROOT}/results/processed/sens_fine_20260311_124431_analysis.json" \
        "${PROJECT_ROOT}/results/processed/sens_dt_small_20260311_124808_analysis.json" \
    --figure-output "${PROJECT_ROOT}/report/figures/sensitivity_summary.pdf" \
    --table-output "${PROJECT_ROOT}/report/tables/sensitivity_summary.tex"

bash "${PROJECT_ROOT}/scripts/compile_and_validate.sh"

python "${PROJECT_ROOT}/scripts/project_audit.py" \
    --project-root "${PROJECT_ROOT}" \
    --winner-analysis "${WINNER_ANALYSIS}" \
    --posterior "${POSTERIOR_MANIFEST}" \
    --pdf "${PROJECT_ROOT}/report/build/main.pdf" \
    --json-output "${PROJECT_ROOT}/results/audit/project_audit.json" \
    --text-output "${PROJECT_ROOT}/results/audit/log_issue_scan.txt"
