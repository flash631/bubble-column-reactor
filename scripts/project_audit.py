#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path


ISSUE_PATTERNS = {
    "alpha_bounding": r"bounding alpha|MULES",
    "continuity_error": r"continuity errors|time step continuity errors",
    "courant_spike": r"Courant Number mean:\s+[0-9.eE+-]+\s+max:\s+([0-9.eE+-]+)",
    "floating_point_exception": r"Floating point exception(?! trapping)",
    "linear_solver_failure": r"FOAM FATAL|solver failed|not converged within",
    "phase_fraction_out_of_bounds": r"phase fraction.*out of bounds|alpha.*out of bounds",
    "postprocessing_failure": r"Traceback|RuntimeError|not converged",
}

REPORT_SENTINEL_PATTERNS = [r"(?<![0-9])1000000(?:\.0+)?(?![0-9])", r"1\.00e\+06"]
REQUIRED_TITLE_BRACES = ["CFD", "PBM", "RPT", "CO2", "OpenFOAM", "Euler-Euler", "kLa", "URCAPA"]
REQUIRED_GENERATED_MACROS = [
    r"\RetainedWinnerScore",
    r"\RetainedWinnerVelocityIPE",
    r"\RetainedWinnerMassTransferHigbieMean",
    r"\RetainedWinnerMassTransferDispersionHigbie",
    r"\DOXCPLMethodName",
    r"\DOXCPLEffectiveKLa",
]
RUN_ID_LEAK_PATTERN = r"\b[a-z0-9]+(?:_[a-z0-9]+)+_\d{8}_\d{6}\b"
AMBIGUOUS_LABEL_PATTERNS = [r"\bLatest-theory\b", r"\bLatest-theory primary\b", r"\bLatest-theory fallback\b"]
PROVENANCE_NOTE_PATTERNS = [
    r"HTML snapshot",
    r"shell-blocked",
    r"stored locally",
    r"archived locally",
    r"local literature corpus",
    r"repository snapshot used",
]


def find_text_hits(root: Path, patterns: list[str], globs: list[str]) -> list[dict[str, object]]:
    hits: list[dict[str, object]] = []
    for glob in globs:
        for path in sorted(root.glob(glob)):
            try:
                lines = path.read_text().splitlines()
            except UnicodeDecodeError:
                continue
            for line_number, line in enumerate(lines, start=1):
                if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in patterns):
                    hits.append(
                        {
                            "path": str(path.relative_to(root)),
                            "line": line_number,
                            "text": line.strip(),
                        }
                    )
    return hits


def scan_log(path: Path) -> dict[str, object]:
    if not path.exists():
        text = ""
    else:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(size - 250_000, 0))
            text = handle.read().decode(errors="ignore")
    max_courant = 0.0
    courant_matches = re.findall(ISSUE_PATTERNS["courant_spike"], text)
    if courant_matches:
        max_courant = max(float(value) for value in courant_matches)
    hits = {
        "alpha_bounding_mentions": len(re.findall(ISSUE_PATTERNS["alpha_bounding"], text, flags=re.IGNORECASE)),
        "continuity_error_mentions": len(re.findall(ISSUE_PATTERNS["continuity_error"], text, flags=re.IGNORECASE)),
        "floating_point_exception": bool(re.search(ISSUE_PATTERNS["floating_point_exception"], text, flags=re.IGNORECASE)),
        "linear_solver_failure": bool(re.search(ISSUE_PATTERNS["linear_solver_failure"], text, flags=re.IGNORECASE)),
        "phase_fraction_out_of_bounds": bool(
            re.search(ISSUE_PATTERNS["phase_fraction_out_of_bounds"], text, flags=re.IGNORECASE)
        ),
        "postprocessing_failure": bool(re.search(ISSUE_PATTERNS["postprocessing_failure"], text, flags=re.IGNORECASE)),
        "max_courant": max_courant,
    }
    status = []
    if hits["floating_point_exception"] or hits["linear_solver_failure"] or hits["phase_fraction_out_of_bounds"]:
        status.append("retire_numerically_failed")
    if hits["max_courant"] > 1.0:
        status.append("courant_spike")
    if hits["postprocessing_failure"]:
        status.append("postprocess_issue")
    if not status:
        status.append("no_critical_issue_detected")
    hits["status"] = status
    return hits


def fmt(value: float) -> str:
    if abs(value) < 1.0e-3 or abs(value) >= 1.0e4:
        return f"{value:.2e}"
    return f"{value:.4f}"


def prose_fmt(value: float, digits: int = 3) -> str:
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-2 or abs(value) >= 1.0e3:
        return f"{value:.{digits}e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{value:.{digits}f}"


def direct_metric(case: dict[str, object], key: str, fallback_profile_key: str | None = None) -> float:
    direct_metrics = case.get("primary_direct_metrics", {})
    if isinstance(direct_metrics.get(key), (int, float)):
        return float(direct_metrics[key])
    if fallback_profile_key is not None:
        if key.endswith("integrated_error"):
            return float(case["profiles"][fallback_profile_key]["integrated_profile_error"])
        if key.endswith("uncertainty_scaled_error"):
            return float(case["profiles"][fallback_profile_key]["uncertainty_scaled_error"])
    return math.nan


def gas_ipe(case: dict[str, object]) -> float:
    return direct_metric(case, "gas_profile_integrated_error", "gas_holdup_z0p25")


def velocity_ipe(case: dict[str, object]) -> float:
    return direct_metric(case, "liquid_velocity_integrated_error", "liquid_velocity_z0p25")


def gas_uncertainty(case: dict[str, object]) -> float:
    return direct_metric(case, "gas_profile_uncertainty_scaled_error", "gas_holdup_z0p25")


def velocity_uncertainty(case: dict[str, object]) -> float:
    return direct_metric(case, "liquid_velocity_uncertainty_scaled_error", "liquid_velocity_z0p25")


def pdf_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    completed = subprocess.run(
        ["pdftotext", str(path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def bibliography_brace_issues(path: Path) -> list[dict[str, object]]:
    issues: list[dict[str, object]] = []
    current_key = None
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("@") and "{" in stripped:
            current_key = stripped.split("{", 1)[1].split(",", 1)[0].strip()
        if stripped.lower().startswith("title"):
            for token in REQUIRED_TITLE_BRACES:
                if token in stripped and f"{{{token}}}" not in stripped:
                    issues.append(
                        {
                            "path": str(path),
                            "line": line_number,
                            "key": current_key,
                            "token": token,
                            "text": stripped,
                        }
                    )
    return issues


def bibliography_provenance_note_issues(path: Path) -> list[dict[str, object]]:
    issues: list[dict[str, object]] = []
    if not path.exists():
        return issues
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in PROVENANCE_NOTE_PATTERNS):
            issues.append({"path": str(path), "line": line_number, "text": line.strip()})
    return issues


def winner_sampling_issues(winner: dict[str, object] | None) -> list[str]:
    if winner is None:
        return []
    sufficiency = winner.get("window_sufficiency", {})
    if sufficiency:
        if not bool(sufficiency.get("sufficient_for_ranked_direct_comparison", False)):
            return [
                "Configured winner does not satisfy the retained-window sufficiency target "
                f"(bulk={sufficiency.get('bulk_holdup_samples')}, "
                f"profiles={sufficiency.get('profile_snapshots')}, "
                f"pressure={sufficiency.get('pressure_samples')}, "
                f"gas={sufficiency.get('gas_signal_samples')})."
            ]
    gas_count = min(
        int(winner.get("profiles", {}).get("gas_holdup_z0p25", {}).get("sample_count", 0)),
        int(winner.get("profiles", {}).get("gas_holdup_z0p40", {}).get("sample_count", 0)),
    )
    vel_count = min(
        int(winner.get("profiles", {}).get("liquid_velocity_z0p25", {}).get("sample_count", 0)),
        int(winner.get("profiles", {}).get("liquid_velocity_z0p40", {}).get("sample_count", 0)),
    )
    history_count = int(winner.get("statistical_convergence", {}).get("sample_count", 0))
    issues: list[str] = []
    if min(gas_count, vel_count) < 2:
        issues.append(
            f"Configured winner has insufficient profile snapshots in the averaging window (gas={gas_count}, velocity={vel_count})."
        )
    if history_count < 2:
        issues.append(f"Configured winner has insufficient holdup-history samples in the averaging window ({history_count}).")
    return issues


def direct_comparable_best(analysis_payloads: list[dict[str, object]]) -> dict[str, object] | None:
    comparable = [
        payload
        for payload in analysis_payloads
        if payload.get("feasibility_gate", {}).get("admissible", False)
        and payload.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False)
        and isinstance(payload.get("final_ranking_score"), (int, float))
        and not any(token in str(payload.get("run_id", "")) for token in ("smoke", "lowfi_baseline", "novel_method01"))
    ]
    if not comparable:
        return None
    sufficient = [
        payload
        for payload in comparable
        if payload.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False)
    ]
    pool = sufficient if sufficient else comparable
    return min(pool, key=lambda payload: float(payload["final_ranking_score"]))


def mass_transfer_table_issues(winner: dict[str, object], table_path: Path) -> list[str]:
    if not table_path.exists():
        return [f"Missing generated mass-transfer table: {table_path}"]
    text = table_path.read_text()
    issues: list[str] = []
    for section_name, values in winner["mass_transfer"]["section_outputs"].items():
        section_key = section_name.split("_")[-1]
        label = f"y={section_key[1:].replace('p', '.')}" if section_key.startswith("y") else section_key
        liquid_pe = (
            abs(float(values["liquid_velocity_m_per_s"])) * float(winner["geometry_m"]["height"])
            / max(float(values["liquid_axial_dispersion_m2_per_s"]), 1.0e-9)
        )
        gas_pe = (
            abs(float(values["gas_velocity_m_per_s"])) * float(winner["geometry_m"]["height"])
            / max(float(values["gas_axial_dispersion_m2_per_s"]), 1.0e-9)
        )
        expected_tokens = [
            label,
            fmt(values["gas_holdup"]),
            fmt(1000.0 * float(values["d32_m"])),
            fmt(values["interfacial_area_m2_per_m3"]),
            fmt(values["slip_velocity_m_per_s"]),
            fmt(liquid_pe),
            fmt(gas_pe),
            fmt(1.0e3 * float(values["screening_mean_kLa_s_inv"])),
        ]
        if not all(token in text for token in expected_tokens):
            issues.append(f"Mass-transfer section row mismatch for {section_name}.")
    global_values = winner["mass_transfer"]["global_screening_values"]
    emulator = winner["mass_transfer"].get("two_phase_axial_dispersion_emulator", {})
    global_fragments = [
        (
            "Sectional arithmetic mean",
            fmt(1.0e3 * float(global_values["screening_mean_kLa_s_inv"])),
        ),
        (
            "Two-phase emulator effective mean",
            fmt(1.0e3 * float(global_values["two_phase_effective_kLa_s_inv"])),
        ),
        (
            "Screening uptake / depletion",
            fmt(float(emulator.get("liquid_uptake_fraction", global_values.get("liquid_uptake_fraction", math.nan)))),
            fmt(float(emulator.get("gas_depletion_fraction", global_values.get("gas_depletion_fraction", math.nan)))),
        ),
    ]
    for fragment in global_fragments:
        if not all(token in text for token in fragment):
            issues.append("Mass-transfer global summary mismatch.")
    return issues


def samt_axd_table_issues(payload: dict[str, object] | None, table_path: Path) -> list[str]:
    if payload is None:
        return []
    if not table_path.exists():
        return [f"Missing generated SAMT-AXD table: {table_path}"]
    text = table_path.read_text()
    issues: list[str] = []
    for section in payload["best_fit"]["sections"]:
        expected_tokens = [
            f"y={float(section['y_m']):.2f}",
            fmt(float(section["gas_holdup"])),
            fmt(float(section["representative_phase_split"]["small_share"])),
            fmt(float(section["representative_phase_split"]["large_share"])),
            fmt(1000.0 * float(section["large_phase"]["diameter_m"])),
            fmt(float(section["large_phase"]["shape_multiplier"])),
            fmt(float(section["large_phase"]["contamination_multiplier"])),
            fmt(1.0e3 * float(section["effective_kLa_s_inv"])),
        ]
        if not all(token in text for token in expected_tokens):
            issues.append(f"SAMT-AXD section row mismatch for {section['section_name']}.")
    for token in (
        fmt(1.0e3 * float(payload["old_surrogate_reference"]["screening_mean_kLa_s_inv"])),
        fmt(1.0e3 * float(payload["old_surrogate_reference"]["effective_kLa_s_inv"])),
        fmt(1.0e3 * float(payload["new_model_reference"]["intrinsic_kLa_s_inv"])),
        fmt(1.0e3 * float(payload["new_model_reference"]["effective_kLa_s_inv"])),
        fmt(float(payload["new_model_reference"]["effective_to_intrinsic_ratio"])),
    ):
        if token not in text:
            issues.append("SAMT-AXD global summary mismatch.")
            break
    return issues


def species_extension_table_issues(
    species_route_payload: dict[str, object] | None,
    samt_payload: dict[str, object] | None,
    table_path: Path,
) -> list[str]:
    if species_route_payload is not None:
        if not table_path.exists():
            return [f"Missing generated species-extension table: {table_path}"]
        text = table_path.read_text()
        issues: list[str] = []
        if "DOX-CPL" not in text:
            issues.append("Mass-transfer/species table is missing the DOX-CPL label.")
        confirmation = species_route_payload["confirmation"]
        for section in confirmation.get("section_summaries", []):
            expected_tokens = [
                str(int(section["section_id"])),
                fmt(float(section["mean_alpha_g"])),
                fmt(float(section["mean_final_C_O2_mol_per_m3"])),
            ]
            if not all(token in text for token in expected_tokens):
                issues.append(f"DOX-CPL section summary mismatch for section {section['section_id']}.")
        for token in (
            fmt(float(confirmation["fitted_effective_to_intrinsic_ratio"])),
            fmt(float(confirmation["field_summary"]["final_mean_C_O2_mol_per_m3"])),
            fmt(float(confirmation["mean_terminal_uptake_fraction"])),
            fmt(float(confirmation["o2_mass_balance_closure_fraction"])),
        ):
            if token not in text:
                issues.append("DOX-CPL global summary mismatch.")
                break
        return issues
    return samt_axd_table_issues(samt_payload, table_path)


def generated_macro_issues(report_root: Path) -> list[str]:
    generated_values = report_root / "sections" / "generated_values.tex"
    if not generated_values.exists():
        return [f"Missing generated values file: {generated_values.relative_to(report_root.parent)}"]
    section_text = "\n".join(path.read_text() for path in sorted((report_root / "sections").glob("*.tex")))
    issues: list[str] = []
    for macro in REQUIRED_GENERATED_MACROS:
        if macro not in section_text:
            issues.append(f"Required generated metric macro not used in report text: {macro}")
    return issues


def parse_generated_macros(path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    if not path.exists():
        return macros
    for match in re.finditer(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{([^}]*)\}", path.read_text()):
        macros[match.group(1)] = match.group(2)
    return macros


def best_legacy_mono(analysis_payloads: list[dict[str, object]]) -> dict[str, object] | None:
    mono_cases = [
        payload
        for payload in analysis_payloads
        if payload.get("phase_mode") == "monodisperse"
        and payload.get("feasibility_gate", {}).get("admissible", False)
        and payload.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False)
    ]
    if not mono_cases:
        return None
    return min(mono_cases, key=lambda payload: float(payload["final_ranking_score"]))


def generated_value_drift_issues(
    report_root: Path,
    winner: dict[str, object] | None,
    prior_tpbm: dict[str, object] | None,
    legacy_mono: dict[str, object] | None,
) -> list[str]:
    generated_values = report_root / "sections" / "generated_values.tex"
    macros = parse_generated_macros(generated_values)
    if not macros:
        return [f"Missing generated values file: {generated_values.relative_to(report_root.parent)}"]
    issues: list[str] = []

    def expect(name: str, actual: str) -> None:
        if macros.get(name) != actual:
            issues.append(f"Generated-value drift for \\{name}: report has {macros.get(name)!r}, expected {actual!r}.")

    if winner is not None:
        expect("RetainedWinnerScore", prose_fmt(float(winner["final_ranking_score"])))
        expect("RetainedWinnerBulkRelativeError", prose_fmt(float(winner["bulk_holdup"]["relative_error"])))
        expect("RetainedWinnerGasIPE", prose_fmt(gas_ipe(winner)))
        expect("RetainedWinnerVelocityIPE", prose_fmt(velocity_ipe(winner)))
    if prior_tpbm is not None:
        expect("PrePassWinnerScore", prose_fmt(float(prior_tpbm["final_ranking_score"])))
        expect("PrePassWinnerBulkRelativeError", prose_fmt(float(prior_tpbm["bulk_holdup"]["relative_error"])))
        expect("PrePassWinnerGasIPE", prose_fmt(gas_ipe(prior_tpbm)))
        expect("PrePassWinnerVelocityIPE", prose_fmt(velocity_ipe(prior_tpbm)))
    if legacy_mono is not None:
        expect("LegacyMonoScore", prose_fmt(float(legacy_mono["final_ranking_score"])))
        expect("LegacyMonoBulkRelativeError", prose_fmt(float(legacy_mono["bulk_holdup"]["relative_error"])))
        expect("LegacyMonoVelocityIPE", prose_fmt(velocity_ipe(legacy_mono)))
    return issues


def ranked_direct_case(case: dict[str, object]) -> bool:
    return (
        bool(case.get("feasibility_gate", {}).get("admissible", False))
        and bool(case.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False))
        and bool(case.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison", False))
    )


def candidate_tag(run_id: str) -> str:
    if run_id.startswith("mgfc_tpbm_m1_"):
        return "M1"
    if run_id.startswith("mgfc_tpbm_m2_"):
        return "M2"
    if run_id.startswith("baseline_"):
        return "Base"
    if run_id.startswith("pipaac_mono3"):
        return "M3"
    if "_a3_" in run_id:
        return "A3"
    if run_id.startswith("urcapa_tpbm_dap_a_"):
        return "A"
    if "_a4_" in run_id:
        return "A4"
    if run_id.startswith("rpmc2rp_l1_"):
        return "L1"
    if run_id.startswith("rpmc2rp_l2_"):
        return "L2"
    if "_b1_" in run_id:
        return "B1"
    if "_b2_" in run_id:
        return "B2"
    if "_c1_" in run_id:
        return "C1"
    if "_c2_" in run_id:
        return "C2"
    if "_e1_" in run_id:
        return "E1"
    if "_f1_" in run_id:
        return "F1"
    if "_f2_" in run_id:
        return "F2"
    if "_g1_" in run_id:
        return "G1"
    if "_h1_" in run_id:
        return "H1"
    if "_h2_" in run_id:
        return "H2"
    if "_j1_" in run_id:
        return "J1"
    if "_j2_" in run_id:
        return "J2"
    if "_k1_" in run_id:
        return "K1"
    if "_k2_" in run_id:
        return "K2"
    if "_m1_" in run_id:
        return "M1"
    if "_m2_" in run_id:
        return "M2"
    if run_id.startswith("hbspan4_tpbm_n1_"):
        return "N1"
    if "_d1_" in run_id:
        return "D1"
    if run_id.startswith("thin3d_"):
        return "T3D"
    if run_id.startswith("urcapa_fb_rdmc_"):
        return "RDMC"
    if run_id.startswith("fixedpoly"):
        return "FP2"
    if run_id.startswith("sizegroup"):
        return "SG"
    return run_id


def pareto_front(analyses: list[dict[str, object]]) -> list[dict[str, object]]:
    front: list[dict[str, object]] = []
    for case in analyses:
        dominated = any(
            other.get("run_id") != case.get("run_id")
            and gas_ipe(other) <= gas_ipe(case)
            and velocity_ipe(other) <= velocity_ipe(case)
            and (
                gas_ipe(other) < gas_ipe(case)
                or velocity_ipe(other) < velocity_ipe(case)
            )
            for other in analyses
        )
        if not dominated:
            front.append(case)
    return front


def table_row_loss_issues(
    root: Path,
    report_tables_dir: Path,
    analysis_payloads: list[dict[str, object]],
    rendered_pdf_text: str,
) -> list[str]:
    issues: list[str] = []
    direct_analyses = [analysis for analysis in analysis_payloads if ranked_direct_case(analysis)]
    if not direct_analyses:
        return []

    bayes_table = report_tables_dir / "bayes_actual_summary.tex"
    bayes_text = bayes_table.read_text() if bayes_table.exists() else ""
    expected_bayes_tags = [
        candidate_tag(str(item["run_id"]))
        for item in direct_analyses
        if any(token in str(item["run_id"]) for token in ("_a4_", "_b1_", "_b2_", "_c1_", "_c2_"))
    ]
    for tag in expected_bayes_tags:
        if tag not in bayes_text:
            issues.append(f"Table row loss in bayes_actual_summary.tex: missing {tag}.")
        if rendered_pdf_text and tag not in rendered_pdf_text:
            issues.append(f"Rendered PDF is missing expected confirmation tag {tag}.")

    pareto_table = report_tables_dir / "pareto_summary.tex"
    pareto_text = pareto_table.read_text() if pareto_table.exists() else ""
    expected_pareto_tags = [candidate_tag(str(item["run_id"])) for item in direct_analyses]
    for tag in expected_pareto_tags:
        if tag not in pareto_text:
            issues.append(f"Table row loss in pareto_summary.tex: missing {tag}.")
        if rendered_pdf_text and tag not in rendered_pdf_text:
            issues.append(f"Rendered PDF is missing expected Pareto tag {tag}.")
    return issues


def duplicate_table_row_issues(report_tables_dir: Path) -> list[str]:
    issues: list[str] = []
    for table_name in ("validation_audit_appendix.tex", "run_comparison_audit.tex"):
        path = report_tables_dir / table_name
        if not path.exists():
            issues.append(f"Missing generated audit table: {path.name}")
            continue
        seen: dict[str, int] = {}
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if "&" not in line or line.lstrip().startswith("\\"):
                continue
            first_cell = line.split("&", 1)[0].strip()
            if not first_cell or first_cell in {"Case", "\\midrule", "\\bottomrule"}:
                continue
            seen[first_cell] = seen.get(first_cell, 0) + 1
        duplicates = sorted(label for label, count in seen.items() if count > 1)
        for label in duplicates:
            issues.append(f"Duplicate generated table row in {table_name}: {label}.")
    return issues


def page_bleed_issues(rendered_pdf_text: str) -> list[str]:
    if not rendered_pdf_text:
        return []
    issues: list[str] = []
    case_labels = [
        "Baseline",
        "Mono comparator",
        "A4 comparator",
        "Retained B1",
        "B2 alternative",
        "RPMC-L1",
        "RPMC-L2",
        "Mono cmp.",
        "FB-RDMC",
        "Fixed-poly",
        "Spanwise cont.",
        "Size-group",
        "Source C1",
        "Source C2",
        "MGFC",
        "MGFC-fallback",
    ]
    joined = "|".join(re.escape(label) for label in case_labels)
    for match in re.finditer(rf"(?m)^\d+(?={joined})", rendered_pdf_text):
        issues.append(f"Page-number bleed detected before case label near '{rendered_pdf_text[match.start():match.start()+20]}'.")
    return issues


def posterior_consistency_issues(
    winner_payload: dict[str, object] | None,
    posterior_payload: dict[str, object] | None,
    novel_method_results_path: Path,
) -> list[str]:
    issues: list[str] = []
    if posterior_payload is not None and winner_payload is not None:
        policy = posterior_payload.get("posterior", {}).get("retention_policy", {})
        retained_run_id = policy.get("retained_run_id")
        posterior_run_ids = {
            str(item.get("run_id"))
            for item in posterior_payload.get("actual_runs", [])
            if item.get("run_id") is not None
        }
        if retained_run_id and winner_payload.get("run_id") in posterior_run_ids and retained_run_id != winner_payload.get("run_id"):
            issues.append(
                f"Posterior/retention inconsistency: posterior policy retains {retained_run_id}, "
                f"but configured winner is {winner_payload.get('run_id')}."
            )
    if novel_method_results_path.exists():
        text = novel_method_results_path.read_text()
        if "selected from an approximate screening posterior" in text:
            issues.append("Novel-method text still implies retention is selected directly from the screening posterior.")
    return issues


def figure_caption_issues(novel_method_results_path: Path) -> list[str]:
    if not novel_method_results_path.exists():
        return []
    text = novel_method_results_path.read_text()
    issues: list[str] = []
    match = re.search(r"\\includegraphics\[.*?\]\{figures/hb_posterior_intervals\.pdf\}.*?\\caption\{([^}]*)\}", text, flags=re.S)
    if match:
        caption = match.group(1).lower()
        if "mass" not in caption and "discrete" not in caption:
            issues.append("Posterior figure caption does not match the discrete posterior-mass visualization.")
    return issues


def raw_run_id_leakage_issues(rendered_pdf_text: str, report_root: Path) -> list[str]:
    issues: list[str] = []
    if rendered_pdf_text and re.search(RUN_ID_LEAK_PATTERN, rendered_pdf_text):
        issues.append("Rendered PDF still leaks at least one raw run ID into publication text or figure labels.")
    report_text = "\n".join(path.read_text() for path in sorted((report_root / "sections").glob("*.tex")))
    if re.search(RUN_ID_LEAK_PATTERN, report_text):
        issues.append("Active report source still contains a raw run ID.")
    return issues


def pareto_claim_issues(
    winner_payload: dict[str, object] | None,
    analysis_payloads: list[dict[str, object]],
    report_tables_dir: Path,
    novel_method_results_path: Path,
) -> list[str]:
    issues: list[str] = []
    if winner_payload is None:
        return issues
    direct_analyses = [analysis for analysis in analysis_payloads if ranked_direct_case(analysis)]
    if not direct_analyses:
        return issues
    front_ids = {str(item["run_id"]) for item in pareto_front(direct_analyses)}
    winner_run_id = str(winner_payload.get("run_id"))
    table_text = (report_tables_dir / "pareto_summary.tex").read_text() if (report_tables_dir / "pareto_summary.tex").exists() else ""
    section_text = novel_method_results_path.read_text() if novel_method_results_path.exists() else ""
    if winner_run_id not in front_ids:
        if "non-dominated front" in table_text.lower() and "absent from that raw front" not in table_text.lower():
            issues.append("Pareto table caption still implies the retained winner lies on the raw non-dominated front.")
        if "non-dominated front" in section_text.lower() and "absent from that raw front" not in section_text.lower():
            issues.append("Novel-method text still implies the retained winner lies on the raw non-dominated front.")
    return issues


def figure_manifest_issues(report_root: Path) -> list[str]:
    issues: list[str] = []
    pareto_manifest = report_root / "figures" / "direct_observable_pareto_manifest.json"
    if pareto_manifest.exists():
        manifest = json.loads(pareto_manifest.read_text())
        if manifest.get("color_metric") != "bulk_holdup_relative_error":
            issues.append("Pareto figure manifest reports a stale color metric.")
        if manifest.get("color_label") != "Bulk-holdup correlation rel. error [-]":
            issues.append("Pareto figure manifest reports a stale colorbar label.")
    else:
        issues.append("Missing Pareto figure manifest; colorbar drift cannot be audited.")
    posterior_manifest = report_root / "figures" / "hb_posterior_intervals_manifest.json"
    if posterior_manifest.exists():
        manifest = json.loads(posterior_manifest.read_text())
        leaked = [label for label in manifest.get("candidate_tags", []) if re.search(RUN_ID_LEAK_PATTERN, label)]
        if leaked:
            issues.append(f"Posterior figure manifest still contains raw run-ID labels: {', '.join(leaked)}.")
    else:
        issues.append("Missing posterior figure manifest; label leakage cannot be audited.")
    score_manifest = report_root / "figures" / "response_score_comparison_manifest.json"
    if score_manifest.exists():
        manifest = json.loads(score_manifest.read_text())
        overlap = sorted(set(manifest.get("admissible_tags", [])) & set(manifest.get("screened_tags", [])))
        if overlap:
            issues.append(f"Score figure mixes admissible and screened tags: {', '.join(overlap)}.")
        if int(manifest.get("font_policy_min_pt", 0)) < 8:
            issues.append("Score figure manifest reports a panel-font policy below 8 pt.")
    else:
        issues.append("Missing score figure manifest; admissible/screened separation cannot be audited.")
    ladder_manifest = report_root / "figures" / "model_ladder_manifest.json"
    if ladder_manifest.exists():
        manifest = json.loads(ladder_manifest.read_text())
        required_nodes = [
            "B1 retained hydrodynamic winner",
            "L1/L2 representative-phase quarantined",
            "DOX-CPL near-coupled continuation",
        ]
        ladder_text = " ".join(
            list(manifest.get("retained_nodes", []))
            + list(manifest.get("historical_nodes", []))
            + list(manifest.get("closeout_nodes", []))
        )
        for node in required_nodes:
            if node not in ladder_text:
                issues.append(f"Model-ladder manifest is stale or incomplete: missing '{node}'.")
        if int(manifest.get("font_policy_min_pt", 0)) < 8:
            issues.append("Model-ladder manifest reports a font policy below 8 pt.")
    else:
        issues.append("Missing model-ladder manifest; ladder staleness cannot be audited.")
    for manifest_name in (
        "sommer_gas_holdup_direct_overlay_manifest.json",
        "sommer_liquid_velocity_direct_overlay_manifest.json",
        "dox_cpl_transport_summary_manifest.json",
    ):
        if not (report_root / "figures" / manifest_name).exists():
            issues.append(f"Missing regenerated figure manifest: {manifest_name}.")
    return issues


def literature_review_source_issues(root: Path) -> list[str]:
    issues: list[str] = []
    literature_review = root / "report" / "sections" / "literature_review.tex"
    literature_table = root / "report" / "tables" / "literature_comparison.tex"
    theory_table = root / "report" / "tables" / "theory_route_map.tex"
    compatibility_table = root / "report" / "tables" / "solver_compatibility_audit.tex"
    theory_refresh_path = root / "results" / "processed" / "latest_theory_refresh.json"
    if literature_review.exists():
        text = literature_review.read_text()
        for forbidden in (
            "HZDR_MultiphaseCasesRepository_2025",
            "OpenFOAM_UserGuide_v13_2025",
            "OpenFOAM_13_Released",
        ):
            if forbidden in text:
                issues.append(f"Literature-review narrative still cites capability source {forbidden}.")
    if literature_table.exists():
        text = literature_table.read_text()
        for forbidden in ("official documentation", "official release note", "repository README", "dataset archive"):
            if forbidden.lower() in text.lower():
                issues.append(f"Literature table still contains non-research source type '{forbidden}'.")
    if theory_refresh_path.exists() and theory_table.exists():
        theory_refresh = json.loads(theory_refresh_path.read_text())
        theory_text = theory_table.read_text().replace("\\allowbreak", "").replace("/ ", "/")
        for route in theory_refresh.get("routes", []):
            label = str(route.get("label", "")).strip().replace("/ ", "/")
            status = str(route.get("status", "")).strip()
            if label and label not in theory_text:
                issues.append(f"Theory route map is missing machine-truth route '{label}'.")
            if status and status not in theory_text:
                issues.append(f"Theory route map is missing machine-truth status '{status}' for route '{label}'.")
    elif theory_refresh_path.exists() and not theory_table.exists():
        issues.append("Missing theory_route_map.tex; theory-refresh manifest is not represented in the report.")
    elif not theory_refresh_path.exists():
        issues.append("Missing latest_theory_refresh.json; theory-route truth is not machine-readable.")
    if not compatibility_table.exists():
        issues.append("Missing solver_compatibility_audit.tex; capability sources were not moved out of the literature review.")
    return issues


def visual_check_issues(root: Path) -> list[str]:
    payload_path = root / "report" / "build" / "visual_check" / "visual_check.json"
    if not payload_path.exists():
        return [f"Missing visual-check payload: {payload_path.relative_to(root)}"]
    payload = json.loads(payload_path.read_text())
    if payload.get("status") != "ok":
        return [
            f"Visual-check flagged page {item['page_number']} with issue {item.get('issue', 'unknown')}."
            for item in payload.get("flagged_pages", [])
        ]
    return []


def memory_file_issues(root: Path, winner_payload: dict[str, object] | None) -> list[str]:
    issues: list[str] = []
    if winner_payload is None:
        return issues
    winner_run_id = str(winner_payload.get("run_id"))
    winner_score = prose_fmt(float(winner_payload.get("final_ranking_score", math.nan)))
    winner_bulk = prose_fmt(float(winner_payload.get("bulk_holdup", {}).get("relative_error", math.nan)))
    for path in (root / "Plans.md", root / "Novel_Method_Optons.md"):
        if not path.exists():
            continue
        text = path.read_text()
        if winner_run_id not in text:
            issues.append(f"{path.name} is missing the current retained winner run ID.")
        if "improved every direct observable" in text:
            issues.append(f"{path.name} still claims monotone improvement across every direct observable.")
        if winner_score not in text and "retained winner" in text.lower():
            issues.append(f"{path.name} is missing the current retained score {winner_score}.")
        if winner_bulk not in text and "retained winner" in text.lower():
            issues.append(f"{path.name} is missing the current retained bulk relative error {winner_bulk}.")
    return issues


def source_map_story_issues(root: Path, winner_payload: dict[str, object] | None) -> list[str]:
    if winner_payload is None:
        return []
    issues: list[str] = []
    distributor = winner_payload.get("distributor_model", {})
    source_mode = str(distributor.get("source_mode", "collapsed_uniform"))
    active_source = source_mode == "reduced_multi_source" and (
        abs(float(distributor.get("effective_core_fraction", 0.34)) - 0.34) > 0.02
        or abs(float(distributor.get("edge_to_core_velocity_ratio", 0.70)) - 0.70) > 0.05
        or abs(float(distributor.get("left_right_skew", 0.0))) > 0.01
    )
    distributor_table = root / "report" / "tables" / "distributor_prior.tex"
    if not distributor_table.exists():
        return [f"Missing distributor prior table: {distributor_table.relative_to(root)}"]
    table_text = distributor_table.read_text()
    if not active_source and "Retained active source deformation & no" not in table_text:
        issues.append("Distributor prior table does not state clearly that the retained branch has no active non-trivial source deformation.")
    report_text = "\n".join(path.read_text() for path in sorted((root / "report" / "sections").glob("*.tex")))
    if not active_source:
        sentences = re.split(r"(?<=[.!?])\s+", report_text)
        positive_hits = []
        for sentence in sentences:
            lower = sentence.lower()
            if "retained" not in lower or "source" not in lower or "non-trivial" not in lower:
                continue
            if any(
                token in lower
                for token in (
                    "not retained because",
                    "no active",
                    "does not carry",
                    "kept inactive",
                    "not used",
                    "source-inactive",
                )
            ):
                continue
            positive_hits.append(sentence.strip())
        if positive_hits:
            issues.append("Active report text still implies that the retained branch carries a non-trivial source map.")
    return issues


def operational_negative_ledger_issues(root: Path) -> list[str]:
    issues: list[str] = []
    verdict_table = root / "report" / "tables" / "novel_methods_verdicts.tex"
    appendix = root / "report" / "sections" / "appendix.tex"
    plans = root / "Plans.md"
    methods = root / "Novel_Method_Optons.md"
    changes = root / "Changes.md"
    texts = {
        "novel_methods_verdicts.tex": verdict_table.read_text() if verdict_table.exists() else "",
        "appendix.tex": appendix.read_text() if appendix.exists() else "",
        "Plans.md": plans.read_text() if plans.exists() else "",
        "Novel_Method_Optons.md": methods.read_text() if methods.exists() else "",
        "Changes.md": changes.read_text() if changes.exists() else "",
    }
    completed_tags: set[str] = set()
    for path in sorted((root / "results" / "processed").glob("*_analysis.json")):
        completed_tags.add(candidate_tag(path.stem.replace("_analysis", "")))

    for path in sorted((root / "results" / "novel_methods").glob("*_stop_summary.json")):
        payload = json.loads(path.read_text())
        tag_match = re.search(r"_([a-z]\d)_\d{8}_\d{6}$", str(payload.get("run_id", "")))
        stop_tag = tag_match.group(1).upper() if tag_match else str(payload.get("run_id", ""))
        if stop_tag in completed_tags:
            continue
        for name, text in texts.items():
            if stop_tag not in text:
                issues.append(f"Operational negative result {stop_tag} is missing from {name}.")
    return issues


def literature_corpus_issues(root: Path) -> list[str]:
    issues: list[str] = []
    catalog_path = root / "literature" / "metadata" / "literature_catalog.json"
    if not catalog_path.exists():
        return [f"Missing literature catalog: {catalog_path.relative_to(root)}"]

    catalog = json.loads(catalog_path.read_text())
    required_fields = {
        "title",
        "authors",
        "year",
        "journal_source",
        "doi",
        "license",
        "url",
        "local_artifact_path",
        "artifact_kind",
        "relevance_tags",
        "adoption_status",
    }
    for row in catalog:
        title = str(row.get("title", ""))
        missing = sorted(field for field in required_fields if not str(row.get(field, "")).strip())
        if missing:
            issues.append(f"Literature catalog entry '{title}' is missing required fields: {', '.join(missing)}.")
        local_artifact = str(row.get("local_artifact_path", "")).strip()
        if local_artifact and not (root / local_artifact).exists():
            issues.append(f"Literature catalog entry '{title}' points to a missing local artifact: {local_artifact}.")
        if str(row.get("cited_in_report", "")).strip().lower() == "yes":
            if not local_artifact:
                issues.append(f"Active cited source '{title}' has no local artifact path.")
            elif Path(local_artifact).suffix.lower() in {".html", ".htm"}:
                html_text = (root / local_artifact).read_text(errors="ignore")
                if "Auto Article Locator" in html_text or "Redirecting" in html_text[:4000]:
                    issues.append(f"Active cited source '{title}' still uses a redirect stub instead of a usable HTML snapshot.")

    active_titles = {str(row.get("title", "")) for row in catalog if str(row.get("cited_in_report", "")).strip().lower() == "yes"}
    required_titles = {
        "Effects of Surfactants on Bubble-Induced Turbulence",
        "Drag and Interfacial Vorticity of Spherical Bubble Contaminated with Soluble Surfactant",
        "Bayesian Calibration of Bubble Size Dynamics Applied to CO2 Gas Fermenters",
        "A Physics-Based Reduced-Order Model to Predict Gas Holdup in Bubble Columns",
        "Anchoring CFD Models to Real-World Bubble Columns Using Wall Pressure Fluctuations",
        "The Influence of the Geometric Properties on the Gas Holdup and Phase Surface Area for Single-Orifice Gas Distributors in a Bubble Column",
        "Comparison of Upper Boundary Treatments for Bubble Column Simulations with the Two-Fluid Model",
        "Numerical Investigation into Effects of Gas Sparger and Horizontal Baffles on Hydrodynamics of Flat Bubble Column",
        "Influence of Bubble Shape on Mass Transfer in Multiphase Media: CFD Analysis of Concentration Gradients",
        "Taylor Dispersion of Bubble Swarms Rising in Quiescent Liquid",
        "Updated Review on the Available Methods for Measurement and Prediction of the Mass Transfer Coefficients in Bubble Columns",
        "Current Limitations for Predicting Liquid Dispersion in Bubble Column Reactors Using Computational Fluid Dynamics",
        "Three-Dimensional CFD Simulations for Characterization of a Rectangular Bubble Column with a Unique Gas Distributor Operating at Extremely Low Superficial Gas Velocities",
    }
    for title in sorted(required_titles - active_titles):
        issues.append(f"Required refreshed source missing from active cited corpus: {title}.")
    return issues


def symbol_definition_issues(root: Path) -> list[str]:
    frontmatter = root / "report" / "sections" / "frontmatter.tex"
    if not frontmatter.exists():
        return []
    text = frontmatter.read_text()
    required_symbols = [
        r"$u_{\mathrm{slip}}$",
        r"$Pe_l$",
        r"$Pe_g$",
        r"$\boldsymbol{\theta}_{\mathrm{cl}}$",
        r"$\boldsymbol{\theta}_{\mathrm{src}}$",
        r"$M$",
    ]
    issues = [f"Undefined-symbol guard: nomenclature is missing {symbol}." for symbol in required_symbols if symbol not in text]
    report_text = "\n".join(path.read_text() for path in sorted((root / "report" / "sections").glob("*.tex")))
    for bad_symbol in (r"$u_{slip}$", r"$P_el$", r"$P_eg$"):
        if bad_symbol in report_text:
            issues.append(f"Legacy symbol form still present in active report text: {bad_symbol}.")
    return issues


def benchmark_registry_issues(root: Path, winner_payload: dict[str, object] | None) -> list[str]:
    registry_path = root / "literature" / "extracted_data" / "benchmark_registry.json"
    issues: list[str] = []
    if not registry_path.exists():
        return [f"Missing benchmark registry: {registry_path.relative_to(root)}"]
    registry = json.loads(registry_path.read_text())
    for key in (
        "primary_direct_experimental_profiles",
        "literature_cfd_comparators",
        "correlation_anchors",
        "secondary_anchors",
    ):
        if not registry.get(key):
            issues.append(f"Benchmark registry missing required section: {key}.")
    expected_classes = {"experimental benchmark", "literature CFD comparator", "correlation", "secondary anchor"}
    if set(registry.get("reporting_labels", [])) != expected_classes:
        issues.append("Benchmark registry reporting labels do not match the required provenance classes.")
    for section in (
        "primary_direct_experimental_profiles",
        "literature_cfd_comparators",
        "correlation_anchors",
        "secondary_anchors",
    ):
        for item in registry.get(section, []):
            reference_file = item.get("reference_file")
            if reference_file and not (root / "literature" / "extracted_data" / str(reference_file)).exists():
                issues.append(f"Benchmark registry points to missing provenance asset: {reference_file}.")
    if winner_payload is not None:
        provenance = winner_payload.get("benchmark_provenance", {})
        if "primary_experimental_benchmark" not in provenance:
            issues.append("Winner analysis is missing the experimental benchmark provenance block.")
        if "literature_cfd_comparator" not in provenance:
            issues.append("Winner analysis is missing the CFD comparator provenance block.")
        if winner_payload.get("bulk_holdup", {}).get("benchmark_classification") != "correlation":
            issues.append("Winner bulk-holdup observable is not labeled as a correlation.")
    return issues


def gate_logic_issues(root: Path, winner_payload: dict[str, object] | None) -> list[str]:
    issues: list[str] = []
    report_text = "\n".join(path.read_text() for path in sorted((root / "report" / "sections").glob("*.tex")))
    for token in (r"G_{\mathrm{adm}}", r"S_{\mathrm{suff}}", r"D_{\mathrm{cmp}}"):
        if token not in report_text:
            issues.append(f"Report is missing explicit gate symbol: {token}.")
    if winner_payload is not None:
        decision_logic = winner_payload.get("decision_logic", {})
        for key in ("G_adm", "S_suff", "D_cmp"):
            if key not in decision_logic:
                issues.append(f"Winner analysis is missing decision logic flag: {key}.")
        if decision_logic.get("G_adm") != winner_payload.get("feasibility_gate", {}).get("admissible"):
            issues.append("Winner decision logic G_adm does not match feasibility gate admissibility.")
        if decision_logic.get("S_suff") != winner_payload.get("window_sufficiency", {}).get("sufficient_for_ranked_direct_comparison"):
            issues.append("Winner decision logic S_suff does not match window sufficiency.")
        if decision_logic.get("D_cmp") != winner_payload.get("score_basis", {}).get("directly_comparable_to_retained_ladder"):
            issues.append("Winner decision logic D_cmp does not match score basis direct comparability.")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--json-output", required=True)
    parser.add_argument("--text-output", required=True)
    parser.add_argument("--winner-analysis")
    parser.add_argument("--posterior")
    parser.add_argument("--pdf")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    logs_dir = root / "logs"
    processed_dir = root / "results" / "processed"
    report_figures_dir = root / "report" / "figures"
    report_tables_dir = root / "report" / "tables"

    markdown_files = sorted(str(path.relative_to(root)) for path in root.rglob("*.md"))
    legacy_predictions = []
    for path in sorted(processed_dir.glob("*_prediction.json")):
        data = json.loads(path.read_text())
        if "global_gas_holdup" in data:
            legacy_predictions.append(
                {
                    "run_id": data.get("run_id", path.stem),
                    "path": str(path.relative_to(root)),
                    "reason": "whole-domain global_gas_holdup payload",
                    "verdict": "retire_invalid_observable",
                }
            )

    analyses = []
    analysis_by_run_id = {}
    analysis_payloads = []
    for path in sorted(processed_dir.glob("*_analysis.json")):
        data = json.loads(path.read_text())
        analysis_payloads.append(data)
        run_id = data.get("run_id", path.stem)
        record = {
            "run_id": run_id,
            "path": str(path.relative_to(root)),
            "response_score": data.get("novel_response_score"),
            "final_ranking_score": data.get("final_ranking_score"),
            "bulk_holdup_relative_error": data.get("bulk_holdup", {}).get("relative_error"),
            "max_courant": data.get("quality", {}).get("max_courant"),
            "startup_max_courant": data.get("quality", {}).get("startup", {}).get("max_courant"),
            "window": data.get("averaging_window_s"),
            "analysis_tag": data.get("analysis_tag", "default"),
            "admissible": data.get("feasibility_gate", {}).get("admissible"),
        }
        analyses.append(record)
        analysis_by_run_id[run_id] = data

    summary_consistency = []
    for path in sorted((root / "results" / "summaries").glob("*.json")):
        data = json.loads(path.read_text())
        run_id = data.get("run_id", path.stem)
        analysis = analysis_by_run_id.get(run_id)
        if analysis is None:
            continue
        summary_consistency.append(
            {
                "run_id": run_id,
                "summary_path": str(path.relative_to(root)),
                "analysis_path": str((processed_dir / f"{run_id}_analysis.json").relative_to(root)),
                "response_score_match": data.get("novel_response_score") == analysis.get("novel_response_score"),
                "bulk_holdup_match": data.get("bulk_holdup", {}).get("mean") == analysis.get("bulk_holdup", {}).get("mean"),
            }
        )

    log_scans = {}
    for path in sorted(logs_dir.glob("*/foamRun.log")):
        run_id = path.parent.name
        log_scans[run_id] = scan_log(path)

    expected_report_figures = {
        "bulk_bias_decomposition.pdf",
        "corrected_bed_holdup_history.pdf",
        "gas_holdup_profile_validation.pdf",
        "gas_profile_coverage.pdf",
        "liquid_velocity_profile_validation.pdf",
        "response_score_comparison.pdf",
        "retention_robustness.pdf",
        "samt_axd_transfer_summary.pdf",
        "sommer_gas_holdup_direct_overlay.pdf",
        "sommer_liquid_velocity_direct_overlay.pdf",
        "sensitivity_summary.pdf",
        "dynamic_observables_summary.pdf",
        "dox_cpl_transport_summary.pdf",
        "model_ladder.pdf",
        "urcapa_method_schematic.pdf",
        "stationarity_window_sufficiency.pdf",
        "pressure_health_audit.pdf",
        "hb_posterior_intervals.pdf",
        "direct_observable_pareto.pdf",
    }
    stale_figures = sorted(
        path.name for path in report_figures_dir.glob("*.pdf") if path.name not in expected_report_figures
    )
    stale_tables = sorted(path.name for path in report_tables_dir.glob("*.tex") if path.name not in {
        "validation_summary.tex",
        "benchmark_provenance.tex",
        "benchmark_case_mapping.tex",
        "case_taxonomy_crosswalk.tex",
        "bulk_bias_decomposition.tex",
        "distributor_prior.tex",
        "gas_profile_coverage.tex",
        "validation_honesty.tex",
        "observable_hierarchy.tex",
        "option1_feasibility.tex",
        "parameter_calibration.tex",
        "mass_transfer_summary.tex",
        "sensitivity_summary.tex",
        "dynamic_summary.tex",
        "ablation_summary.tex",
        "prescreener_summary.tex",
        "literature_comparison.tex",
        "run_comparison_summary.tex",
        "run_comparison_audit.tex",
        "validation_audit_appendix.tex",
        "novel_methods_verdicts.tex",
        "bayes_actual_summary.tex",
        "bayes_posterior_intervals.tex",
        "sequential_stopping_summary.tex",
        "posterior_predictive_checks.tex",
        "pareto_summary.tex",
        "retention_robustness.tex",
        "leave_one_out.tex",
        "retained_claims_audit.tex",
        "species_consistency_audit.tex",
        "theory_route_map.tex",
        "solver_compatibility_audit.tex",
    })

    legacy_metric_hits = find_text_hits(
        root,
        patterns=[r"global_gas_holdup", r"air_water_global_gas_holdup_reference"],
        globs=[
            "report/**/*.tex",
            "results/**/*.json",
            "results/**/*.csv",
            "scripts/**/*.py",
            "scripts/**/*.sh",
        ],
    )
    legacy_metric_hits = [hit for hit in legacy_metric_hits if "results/audit/" not in hit["path"]]
    active_legacy_metric_hits = [
        hit for hit in legacy_metric_hits
        if not any(
            token in hit["path"]
            for token in (
                "lowfi_baseline_20260310_025822",
                "novel_method01_20260310_030459",
                "project_audit",
                "log_issue_scan",
                "results/audit/",
            )
        )
    ]

    benchmark_registry_path = root / "literature" / "extracted_data" / "benchmark_registry.json"
    benchmark_registry = json.loads(benchmark_registry_path.read_text()) if benchmark_registry_path.exists() else {}

    winner_payload = json.loads(Path(args.winner_analysis).read_text()) if args.winner_analysis else None
    posterior_payload = json.loads(Path(args.posterior).read_text()) if args.posterior else None
    best_direct_comparable = direct_comparable_best(analysis_payloads)
    legacy_mono = best_legacy_mono(analysis_payloads)
    prior_tpbm = analysis_by_run_id.get("urcapa_tpbm_dap_a4_20260312_103853")
    rendered_pdf_text = pdf_text(Path(args.pdf)) if args.pdf else ""

    report_sentinel_hits = find_text_hits(
        root,
        patterns=REPORT_SENTINEL_PATTERNS,
        globs=["report/**/*.tex"],
    )
    ambiguous_label_hits = find_text_hits(
        root,
        patterns=AMBIGUOUS_LABEL_PATTERNS,
        globs=["report/**/*.tex"],
    )
    bib_report = root / "report" / "bib" / "references.bib"
    bib_literature = root / "literature" / "bib" / "references.bib"
    bibliography_issues = bibliography_brace_issues(bib_report) + bibliography_brace_issues(bib_literature)
    bibliography_provenance_issues = bibliography_provenance_note_issues(bib_report) + bibliography_provenance_note_issues(bib_literature)
    bibliography_sync_ok = bib_report.read_text() == bib_literature.read_text() if bib_report.exists() and bib_literature.exists() else False
    macro_issues = generated_macro_issues(root / "report")
    macro_drift_issues = generated_value_drift_issues(root / "report", winner_payload, prior_tpbm, legacy_mono)
    samt_axd_payload = json.loads((processed_dir / "hburcapa_tpbm_b1_samt_axd.json").read_text()) if (processed_dir / "hburcapa_tpbm_b1_samt_axd.json").exists() else None
    species_route_payload = json.loads((processed_dir / "hburcapa_tpbm_b1_dox_cpl.json").read_text()) if (processed_dir / "hburcapa_tpbm_b1_dox_cpl.json").exists() else None
    winner_table_issues = species_extension_table_issues(species_route_payload, samt_axd_payload, report_tables_dir / "mass_transfer_summary.tex")
    winner_sampling = winner_sampling_issues(winner_payload)
    row_loss_issues = table_row_loss_issues(root, report_tables_dir, analysis_payloads, rendered_pdf_text)
    duplicate_row_issues = duplicate_table_row_issues(report_tables_dir)
    bleed_issues = page_bleed_issues(rendered_pdf_text)
    posterior_logic_issues = posterior_consistency_issues(
        winner_payload,
        posterior_payload,
        root / "report" / "sections" / "novel_method_results.tex",
    )
    figure_issues = figure_caption_issues(root / "report" / "sections" / "novel_method_results.tex")
    run_id_leakage_issues = raw_run_id_leakage_issues(rendered_pdf_text, root / "report")
    pareto_issues = pareto_claim_issues(
        winner_payload,
        analysis_payloads,
        report_tables_dir,
        root / "report" / "sections" / "novel_method_results.tex",
    )
    manifest_issues = figure_manifest_issues(root / "report")
    literature_review_issues = literature_review_source_issues(root)
    visual_issues = visual_check_issues(root)
    memory_issues = memory_file_issues(root, winner_payload)
    source_story_issues = source_map_story_issues(root, winner_payload)
    operational_ledger_issues = operational_negative_ledger_issues(root)
    literature_issues = literature_corpus_issues(root)
    symbol_issues = symbol_definition_issues(root)
    registry_issues = benchmark_registry_issues(root, winner_payload)
    gate_logic_failures = gate_logic_issues(root, winner_payload)
    winner_mismatch = []
    if winner_payload is not None:
        if not winner_payload.get("score_basis", {}).get("directly_comparable_to_retained_ladder", False):
            winner_mismatch.append("Configured winner is not directly comparable to the retained ladder.")
        if not winner_payload.get("feasibility_gate", {}).get("admissible", False):
            winner_mismatch.append("Configured winner is inadmissible.")
        if best_direct_comparable and best_direct_comparable.get("run_id") != winner_payload.get("run_id"):
            winner_mismatch.append(
                f"Configured winner {winner_payload.get('run_id')} does not match best directly comparable admissible run {best_direct_comparable.get('run_id')}."
            )

    consistency_failures = []
    if not bibliography_sync_ok:
        consistency_failures.append("Report and literature bibliography files differ.")
    consistency_failures.extend(winner_mismatch)
    consistency_failures.extend(winner_table_issues)
    consistency_failures.extend(winner_sampling)
    consistency_failures.extend(macro_issues)
    consistency_failures.extend(macro_drift_issues)
    consistency_failures.extend(row_loss_issues)
    consistency_failures.extend(duplicate_row_issues)
    consistency_failures.extend(bleed_issues)
    consistency_failures.extend(posterior_logic_issues)
    consistency_failures.extend(figure_issues)
    consistency_failures.extend(run_id_leakage_issues)
    consistency_failures.extend(pareto_issues)
    consistency_failures.extend(manifest_issues)
    consistency_failures.extend(literature_review_issues)
    consistency_failures.extend(visual_issues)
    consistency_failures.extend(memory_issues)
    consistency_failures.extend(source_story_issues)
    consistency_failures.extend(operational_ledger_issues)
    consistency_failures.extend(literature_issues)
    consistency_failures.extend(symbol_issues)
    consistency_failures.extend(registry_issues)
    consistency_failures.extend(gate_logic_failures)
    consistency_failures.extend(
        [
            f"Sentinel leaked into report asset: {hit['path']}:{hit['line']}"
            for hit in report_sentinel_hits
        ]
    )
    consistency_failures.extend(
        [
            f"Ambiguous label leaked into active asset: {hit['path']}:{hit['line']}"
            for hit in ambiguous_label_hits
        ]
    )
    consistency_failures.extend(
        [
            f"Bibliography title protection failure in {issue['path']}:{issue['line']} for token {issue['token']}"
            for issue in bibliography_issues
        ]
    )
    consistency_failures.extend(
        [
            f"Bibliography provenance note leaked in {issue['path']}:{issue['line']}"
            for issue in bibliography_provenance_issues
        ]
    )
    if stale_figures or stale_tables:
        consistency_failures.append("Stale report assets detected.")

    audit = {
        "markdown_files_found": markdown_files,
        "markdown_policy_ok": markdown_files == ["Changes.md", "Novel_Method_Optons.md", "Plans.md"],
        "legacy_predictions": legacy_predictions,
        "legacy_metric_hits": legacy_metric_hits,
        "active_legacy_metric_hits": active_legacy_metric_hits,
        "analysis_runs": analyses,
        "best_ranked_run": best_direct_comparable,
        "summary_consistency": summary_consistency,
        "benchmark_registry": benchmark_registry,
        "log_scans": log_scans,
        "report_sentinel_hits": report_sentinel_hits,
        "ambiguous_label_hits": ambiguous_label_hits,
        "bibliography_sync_ok": bibliography_sync_ok,
        "bibliography_title_protection_issues": bibliography_issues,
        "bibliography_provenance_note_issues": bibliography_provenance_issues,
        "generated_macro_issues": macro_issues,
        "generated_value_drift_issues": macro_drift_issues,
        "winner_consistency_issues": winner_mismatch,
        "winner_mass_transfer_table_issues": winner_table_issues,
        "winner_sampling_issues": winner_sampling,
        "table_row_loss_issues": row_loss_issues,
        "posterior_logic_issues": posterior_logic_issues,
        "figure_caption_issues": figure_issues,
        "raw_run_id_leakage_issues": run_id_leakage_issues,
        "pareto_claim_issues": pareto_issues,
        "figure_manifest_issues": manifest_issues,
        "memory_file_issues": memory_issues,
        "source_map_story_issues": source_story_issues,
        "operational_negative_ledger_issues": operational_ledger_issues,
        "literature_corpus_issues": literature_issues,
        "symbol_definition_issues": symbol_issues,
        "benchmark_registry_issues": registry_issues,
        "gate_logic_issues": gate_logic_failures,
        "consistency_gate_failures": consistency_failures,
        "stale_report_assets": {
            "figures": stale_figures,
            "tables": stale_tables,
        },
    }

    json_output = Path(args.json_output)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(audit, indent=2))

    lines = [
        "Project audit summary",
        "",
        "Markdown files found:",
        *[f"- {item}" for item in markdown_files],
        f"- markdown policy ok: {audit['markdown_policy_ok']}",
        "",
        "Legacy invalid prediction payloads:",
        *[
            f"- {item['run_id']}: {item['verdict']} ({item['path']})"
            for item in legacy_predictions
        ],
        "",
        "Active legacy-metric hits outside retired history:",
        "",
        "Run log quality scan:",
    ]
    if active_legacy_metric_hits:
        lines.extend(
            [
                f"- {item['path']}:{item['line']} -> {item['text']}"
                for item in active_legacy_metric_hits
            ]
        )
    else:
        lines.append("- none")
    for run_id, scan in log_scans.items():
        lines.append(
            f"- {run_id}: maxCo={scan['max_courant']:.3f}, "
            f"continuity_mentions={scan['continuity_error_mentions']}, status={','.join(scan['status'])}"
        )
    if best_direct_comparable:
        lines.extend(
            [
                "",
                "Best directly comparable admissible analysis:",
                f"- {best_direct_comparable['run_id']}: J={float(best_direct_comparable['final_ranking_score']):.3f}, gas_IPE={gas_ipe(best_direct_comparable):.3f}, vel_IPE={velocity_ipe(best_direct_comparable):.3f}, bulk_rel={float(best_direct_comparable['bulk_holdup']['relative_error']):.3f}, startup_maxCo={best_direct_comparable['startup_metrics']['max_courant']}",
            ]
        )
    lines.extend(
        [
            "",
            "Report sentinel hits:",
            *([f"- {hit['path']}:{hit['line']} -> {hit['text']}" for hit in report_sentinel_hits] if report_sentinel_hits else ["- none"]),
            "",
            "Ambiguous label hits:",
            *([f"- {hit['path']}:{hit['line']} -> {hit['text']}" for hit in ambiguous_label_hits] if ambiguous_label_hits else ["- none"]),
            "",
            "Bibliography protection issues:",
            *([
                f"- {issue['path']}:{issue['line']} ({issue['key']}): missing braces around {issue['token']}"
                for issue in bibliography_issues
            ] if bibliography_issues else ["- none"]),
            "",
            "Bibliography provenance-note issues:",
            *([f"- {issue['path']}:{issue['line']} -> {issue['text']}" for issue in bibliography_provenance_issues] if bibliography_provenance_issues else ["- none"]),
            "",
            "Consistency gate failures:",
            *([f"- {item}" for item in consistency_failures] if consistency_failures else ["- none"]),
            "",
            "Stale report assets detected:",
            f"- figures: {', '.join(stale_figures) if stale_figures else 'none'}",
            f"- tables: {', '.join(stale_tables) if stale_tables else 'none'}",
        ]
    )
    Path(args.text_output).write_text("\n".join(lines) + "\n")

    if consistency_failures or not audit["markdown_policy_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
