#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path


def write_csv(path: Path, rows: list[dict[str, float | str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ganguli_bulk_holdup(ug: float, hole_diameter: float) -> float:
    gravity = 9.81
    rho_l = 1000.0
    sigma = 0.07
    return 5.735 * ((ug**2 / (hole_diameter * gravity)) ** 0.67) * (
        ((hole_diameter**2 * rho_l * gravity) / sigma) ** 0.63
    )


def read_zip_csv(zip_path: Path, member: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as handle:
            text = io.TextIOWrapper(handle, encoding="utf-8-sig")
            return list(csv.DictReader(text))


def sommer_gas_profile_rows(zip_path: Path, case_name: str, z_mm: int) -> list[dict[str, float]]:
    rows = read_zip_csv(zip_path, f"{case_name}/Z_{z_mm}/Gas_Eg_ub_over_x.csv")
    cleaned_rows = []
    for row in rows:
        if not row["X [mm]"].strip():
            continue
        cleaned_rows.append(
            {
                "x_m": 1.0e-3 * float(row["X [mm]"]),
                "gas_holdup": 1.0e-2 * float(row["E_g [-%]"]),
                "gas_holdup_uncertainty": 1.0e-2 * float(row["Abweichung_Eg [-]"]),
                "bubble_rise_velocity_m_per_s": 1.0e-3 * float(row["u_b [mm/s]"]),
                "bubble_rise_velocity_uncertainty_m_per_s": 1.0e-3 * float(row["Abweichung_ub [-]"]),
            }
        )
    return cleaned_rows


def sommer_liquid_profile_rows(zip_path: Path, case_name: str, z_mm: int) -> list[dict[str, float]]:
    rows = read_zip_csv(zip_path, f"{case_name}/Z_{z_mm}/Liquid_v_z_over_x.csv")
    cleaned_rows = []
    for row in rows:
        if not row["x [m]"].strip():
            continue
        cleaned_rows.append(
            {
                "x_m": float(row["x [m]"]),
                "liquid_velocity_m_per_s": float(row["Avg Vz [m/s]"]),
                "liquid_velocity_uncertainty_m_per_s": float(row["uncertainty [m/s]"]),
            }
        )
    return cleaned_rows


def plane_tag(z_mm: int) -> str:
    return f"z0p{z_mm // 10:02d}".replace("00", "0")


def plane_label(z_mm: int) -> str:
    return f"z = {z_mm / 1000.0:.2f} m"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Correlation / CFD-comparator legacy benchmark kept for secondary use only.
    bulk_rows = [
        {
            "source": "Ganguli et al. 2026 Eq. 24",
            "superficial_gas_velocity_m_per_s": 0.002,
            "hole_diameter_m": 0.0002,
            "liquid_bed_gas_holdup": ganguli_bulk_holdup(0.002, 0.0002),
        }
    ]
    write_csv(
        output_dir / "ganguli_2026_bulk_holdup_reference.csv",
        bulk_rows,
        [
            "source",
            "superficial_gas_velocity_m_per_s",
            "hole_diameter_m",
            "liquid_bed_gas_holdup",
        ],
    )

    ganguli_gas_profile_rows = [
        {"x_m": 0.020, "gas_holdup": 0.0063},
        {"x_m": 0.035, "gas_holdup": 0.00625},
        {"x_m": 0.050, "gas_holdup": 0.0066},
        {"x_m": 0.065, "gas_holdup": 0.00625},
        {"x_m": 0.080, "gas_holdup": 0.0050},
        {"x_m": 0.095, "gas_holdup": 0.0050},
    ]
    write_csv(
        output_dir / "ganguli_2026_fig6_gas_holdup_z0p25.csv",
        ganguli_gas_profile_rows,
        ["x_m", "gas_holdup"],
    )

    ganguli_velocity_profile_rows = [
        {"x_m": 0.000, "liquid_velocity_m_per_s": -0.0024},
        {"x_m": 0.020, "liquid_velocity_m_per_s": 0.0041},
        {"x_m": 0.040, "liquid_velocity_m_per_s": 0.0045},
        {"x_m": 0.060, "liquid_velocity_m_per_s": 0.0041},
        {"x_m": 0.080, "liquid_velocity_m_per_s": 0.0010},
        {"x_m": 0.090, "liquid_velocity_m_per_s": -0.0015},
        {"x_m": 0.098, "liquid_velocity_m_per_s": -0.0060},
        {"x_m": 0.100, "liquid_velocity_m_per_s": 0.0000},
    ]
    write_csv(
        output_dir / "ganguli_2026_fig6_liquid_velocity_z0p25.csv",
        ganguli_velocity_profile_rows,
        ["x_m", "liquid_velocity_m_per_s"],
    )

    ganguli_provenance = {
        "dataset_name": "ganguli_2026_rectangular_column_cfd_comparator",
        "source_classification": "literature CFD comparator",
        "source_article": {
            "authors": "Ganguli, Rasaniya, and Maurya",
            "year": 2026,
            "journal": "Micromachines",
            "doi": "10.3390/mi17020191",
            "title": "Three-Dimensional CFD Simulations for Characterization of a Rectangular Bubble Column with a Unique Gas Distributor Operating at Extremely Low Superficial Gas Velocities",
        },
        "datasets": [
            {
                "file": "ganguli_2026_bulk_holdup_reference.csv",
                "observable": "liquid_bed_gas_holdup",
                "classification": "correlation",
                "method": "Direct evaluation of Eq. (24) for Ug = 0.002 m/s and hole diameter = 200 um.",
                "uncertainty_note": "Correlation-based benchmark, not a direct experimental point.",
            },
            {
                "file": "ganguli_2026_fig6_gas_holdup_z0p25.csv",
                "observable": "cross_column_gas_holdup_profile",
                "classification": "literature CFD comparator",
                "method": "Manual digitization from Fig. 6(b), z = 0.25 m, Ug = 0.002 m/s, 200 um distributor.",
                "axis_units": {"x_m": "m", "gas_holdup": "-"},
                "digitization_uncertainty": {"x_m": 0.0015, "gas_holdup": 0.00025},
            },
            {
                "file": "ganguli_2026_fig6_liquid_velocity_z0p25.csv",
                "observable": "cross_column_liquid_axial_velocity_profile",
                "classification": "literature CFD comparator",
                "method": "Manual digitization from Fig. 6(a), z = 0.25 m, Ug = 0.002 m/s, 200 um distributor.",
                "axis_units": {"x_m": "m", "liquid_velocity_m_per_s": "m/s"},
                "digitization_uncertainty": {"x_m": 0.0015, "liquid_velocity_m_per_s": 0.0004},
            },
        ],
        "notes": [
            "Ganguli et al. (2026) is a CFD study and is retained only as a literature comparator plus correlation anchor.",
            "The manual profile digitization is intentionally sparse because the published panel is low resolution.",
        ],
    }
    (output_dir / "ganguli_2026_reference_provenance.json").write_text(
        json.dumps(ganguli_provenance, indent=2)
    )

    rodare_zip = output_dir / "rodare_sommer_2023" / "Data_Two_Phase.zip"
    sommer_case = "T1_Jg_2_Di_200"
    direct_profiles: list[dict[str, object]] = []
    for z_mm in (100, 250, 400):
        tag = plane_tag(z_mm)
        gas_file = f"sommer_2023_t1_gas_holdup_{tag}.csv"
        liquid_file = f"sommer_2023_t1_liquid_velocity_{tag}.csv"
        gas_rows = sommer_gas_profile_rows(rodare_zip, sommer_case, z_mm)
        liquid_rows = sommer_liquid_profile_rows(rodare_zip, sommer_case, z_mm)
        write_csv(
            output_dir / gas_file,
            gas_rows,
            [
                "x_m",
                "gas_holdup",
                "gas_holdup_uncertainty",
                "bubble_rise_velocity_m_per_s",
                "bubble_rise_velocity_uncertainty_m_per_s",
            ],
        )
        write_csv(
            output_dir / liquid_file,
            liquid_rows,
            [
                "x_m",
                "liquid_velocity_m_per_s",
                "liquid_velocity_uncertainty_m_per_s",
            ],
        )
        direct_profiles.extend(
            [
                {
                    "dataset_id": f"sommer_2023_t1_gas_{tag}",
                    "profile_key": f"gas_holdup_{tag}",
                    "sample_section_name": f"crossSection_y{tag[1:]}",
                    "reference_file": gas_file,
                    "reference_field": "gas_holdup",
                    "uncertainty_field": "gas_holdup_uncertainty",
                    "observable_group": "gas_holdup_profile",
                    "classification": "experimental benchmark",
                    "plane_coordinate_m": z_mm / 1000.0,
                    "plane_label": plane_label(z_mm),
                    "reference_label": f"Sommer et al. RODARE T1 experimental gas holdup ({plane_label(z_mm)})",
                },
                {
                    "dataset_id": f"sommer_2023_t1_liquid_{tag}",
                    "profile_key": f"liquid_velocity_{tag}",
                    "sample_section_name": f"crossSection_y{tag[1:]}",
                    "reference_file": liquid_file,
                    "reference_field": "liquid_velocity_m_per_s",
                    "uncertainty_field": "liquid_velocity_uncertainty_m_per_s",
                    "observable_group": "liquid_velocity_profile",
                    "classification": "experimental benchmark",
                    "plane_coordinate_m": z_mm / 1000.0,
                    "plane_label": plane_label(z_mm),
                    "reference_label": f"Sommer et al. RODARE T1 experimental liquid velocity ({plane_label(z_mm)})",
                },
            ]
        )

    sommer_provenance = {
        "dataset_name": "sommer_rodare_2023_two_phase_t1",
        "source_classification": "experimental benchmark",
        "source_record": {
            "repository": "RODARE",
            "record_id": 2176,
            "doi": "10.14278/rodare.2176",
            "title": "Hydrodynamics in a bubble column – Part 1: Two-phase flow",
            "record_url": "https://rodare.hzdr.de/record/2176",
            "related_article_doi": "10.1002/ceat.202300130",
        },
        "matched_case": {
            "case_id": sommer_case,
            "superficial_gas_velocity_m_per_s": 0.002,
            "nominal_distributor_diameter_m": 0.0002,
        },
        "datasets": [
            {
                "file": f"sommer_2023_t1_gas_holdup_{plane_tag(z_mm)}.csv",
                "observable": "cross_column_gas_holdup_profile",
                "classification": "experimental benchmark",
                "plane_coordinate_m": z_mm / 1000.0,
                "axis_units": {
                    "x_m": "m",
                    "gas_holdup": "-",
                    "gas_holdup_uncertainty": "-",
                    "bubble_rise_velocity_m_per_s": "m/s",
                    "bubble_rise_velocity_uncertainty_m_per_s": "m/s",
                },
                "method": f"Direct extract from RODARE T1_Jg_2_Di_200 / Z_{z_mm} Gas_Eg_ub_over_x.csv.",
            }
            for z_mm in (100, 250, 400)
        ]
        + [
            {
                "file": f"sommer_2023_t1_liquid_velocity_{plane_tag(z_mm)}.csv",
                "observable": "cross_column_liquid_axial_velocity_profile",
                "classification": "experimental benchmark",
                "plane_coordinate_m": z_mm / 1000.0,
                "axis_units": {
                    "x_m": "m",
                    "liquid_velocity_m_per_s": "m/s",
                    "liquid_velocity_uncertainty_m_per_s": "m/s",
                },
                "method": f"Direct extract from RODARE T1_Jg_2_Di_200 / Z_{z_mm} Liquid_v_z_over_x.csv.",
            }
            for z_mm in (100, 250, 400)
        ],
        "notes": [
            "The RODARE archive is treated as the primary experimental validation source for local gas holdup and liquid axial velocity.",
            "Gas holdup values are converted from reported percent units to void-fraction units by dividing by 100.",
            "The present report uses the z = 0.25 m and z = 0.40 m planes as the primary direct comparison basis because those planes match the available current CFD sample sections and provide stronger mid-column coverage.",
        ],
    }
    (output_dir / "sommer_2023_reference_provenance.json").write_text(
        json.dumps(sommer_provenance, indent=2)
    )

    dynamic_anchor_provenance = {
        "dataset_name": "dynamic_secondary_anchors",
        "source_classification": "secondary anchor",
        "notes": [
            "No direct benchmark wall-pressure trace exists for the retained operating point.",
            "Pressure remains a secondary low-frequency hydrodynamic anchor and is capped so it cannot overturn stronger direct-profile evidence.",
        ],
        "source_articles": [
            {
                "authors": "Kumar and Ranade",
                "year": 2026,
                "doi": "10.1021/acsengineeringau.5c00090",
                "title": "Anchoring CFD Models to Real-World Bubble Columns Using Wall Pressure Fluctuations",
            }
        ],
    }
    (output_dir / "dynamic_anchor_provenance.json").write_text(
        json.dumps(dynamic_anchor_provenance, indent=2)
    )

    benchmark_registry = {
        "primary_direct_experimental_profiles": [
            item for item in direct_profiles if item["profile_key"] in {
                "gas_holdup_z0p25",
                "gas_holdup_z0p40",
                "liquid_velocity_z0p25",
                "liquid_velocity_z0p40",
            }
        ],
        "supplemental_experimental_profiles": [
            item for item in direct_profiles if item["profile_key"] in {
                "gas_holdup_z0p10",
                "liquid_velocity_z0p10",
            }
        ],
        "literature_cfd_comparators": [
            {
                "dataset_id": "ganguli_2026_gas_z0p25",
                "profile_key": "ganguli_cfd_gas_holdup_z0p25",
                "reference_file": "ganguli_2026_fig6_gas_holdup_z0p25.csv",
                "reference_field": "gas_holdup",
                "observable_group": "gas_holdup_profile",
                "classification": "literature CFD comparator",
                "plane_coordinate_m": 0.25,
                "plane_label": "z = 0.25 m",
                "reference_label": "Ganguli et al. (2026) CFD gas-holdup comparator",
            },
            {
                "dataset_id": "ganguli_2026_liquid_z0p25",
                "profile_key": "ganguli_cfd_liquid_velocity_z0p25",
                "reference_file": "ganguli_2026_fig6_liquid_velocity_z0p25.csv",
                "reference_field": "liquid_velocity_m_per_s",
                "observable_group": "liquid_velocity_profile",
                "classification": "literature CFD comparator",
                "plane_coordinate_m": 0.25,
                "plane_label": "z = 0.25 m",
                "reference_label": "Ganguli et al. (2026) CFD liquid-velocity comparator",
            },
        ],
        "correlation_anchors": [
            {
                "dataset_id": "ganguli_2026_bulk_holdup_correlation",
                "reference_file": "ganguli_2026_bulk_holdup_reference.csv",
                "reference_field": "liquid_bed_gas_holdup",
                "classification": "correlation",
                "reference_label": "Ganguli et al. (2026) Eq. 24 low-Ug correlation",
            }
        ],
        "secondary_anchors": [
            {
                "dataset_id": "pressure_low_frequency_anchor",
                "classification": "secondary anchor",
                "reference_file": "dynamic_anchor_provenance.json",
                "reference_label": "Wall-pressure literature anchor",
            }
        ],
        "reporting_labels": [
            "experimental benchmark",
            "literature CFD comparator",
            "correlation",
            "secondary anchor",
        ],
    }
    (output_dir / "benchmark_registry.json").write_text(
        json.dumps(benchmark_registry, indent=2)
    )

    legacy_air_water_rows = [
        {
            "source": "Legacy placeholder retained for historical audit compatibility only",
            "superficial_gas_velocity_m_per_s": 0.002,
            "liquid_bed_gas_holdup": ganguli_bulk_holdup(0.002, 0.0002),
        }
    ]
    write_csv(
        output_dir / "air_water_global_gas_holdup_reference.csv",
        legacy_air_water_rows,
        ["source", "superficial_gas_velocity_m_per_s", "liquid_bed_gas_holdup"],
    )
    (output_dir / "air_water_global_gas_holdup_reference_provenance.json").write_text(
        json.dumps(
            {
                "dataset_name": "legacy_air_water_global_gas_holdup_reference",
                "source_classification": "retired legacy placeholder",
                "notes": [
                    "Retained only so the audit can detect stale references to the retired whole-domain global-gas-holdup chain.",
                    "This file must not be used as an active validation source.",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
