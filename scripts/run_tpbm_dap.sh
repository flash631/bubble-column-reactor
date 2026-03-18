#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env
ensure_layout
require_single_run_guard

RUN_PREFIX="${RUN_PREFIX:-urcapa_tpbm_dap}"
CASE_KIND="${CASE_KIND:-novel}"
DRAG_MODEL="${DRAG_MODEL:-IshiiZuber}"
DRAG_EXTRA_LIBS="${DRAG_EXTRA_LIBS:-}"
DRAG_A="${DRAG_A:-24.0}"
DRAG_DIAMETER_CLEAN_M="${DRAG_DIAMETER_CLEAN_M:-0.0030}"
DRAG_DIAMETER_CONTAMINATED_M="${DRAG_DIAMETER_CONTAMINATED_M:-0.0044}"
DRAG_SLIP_CLEAN_MPS="${DRAG_SLIP_CLEAN_MPS:-0.16}"
DRAG_SLIP_CONTAMINATED_MPS="${DRAG_SLIP_CONTAMINATED_MPS:-0.26}"
DRAG_ALPHA_CONTAMINATED="${DRAG_ALPHA_CONTAMINATED:-0.012}"
DRAG_EOTVOS_CLEAN="${DRAG_EOTVOS_CLEAN:-1.0}"
DRAG_EOTVOS_CONTAMINATED="${DRAG_EOTVOS_CONTAMINATED:-4.0}"
DRAG_WALL_BAND_FRACTION="${DRAG_WALL_BAND_FRACTION:-0.18}"
DRAG_DISTRIBUTOR_DECAY_FRACTION="${DRAG_DISTRIBUTOR_DECAY_FRACTION:-0.22}"
DRAG_FREE_SURFACE_BAND_FRACTION="${DRAG_FREE_SURFACE_BAND_FRACTION:-0.16}"
DRAG_CLEAN_LOWER_FRACTION="${DRAG_CLEAN_LOWER_FRACTION:-0.86}"
DRAG_CONTAMINATED_UPPER_FRACTION="${DRAG_CONTAMINATED_UPPER_FRACTION:-1.12}"
DRAG_CHI_GAIN="${DRAG_CHI_GAIN:-1.0}"
DRAG_SHAPE_RESPONSE_SCALE="${DRAG_SHAPE_RESPONSE_SCALE:-1.0}"
DRAG_FILTER_STRENGTH="${DRAG_FILTER_STRENGTH:-0.0}"
DRAG_FILTER_CELL_RATIO_THRESHOLD="${DRAG_FILTER_CELL_RATIO_THRESHOLD:-1.10}"
DRAG_FILTER_CELL_RATIO_FULL="${DRAG_FILTER_CELL_RATIO_FULL:-0.75}"
LIFT_MODEL="${LIFT_MODEL:-constantCoefficient}"
LIFT_COEFF="${LIFT_COEFF:-0.10}"
TD_MODEL="${TD_MODEL:-Burns}"
TD_SIGMA="${TD_SIGMA:-0.90}"
BIT_CMUB="${BIT_CMUB:-0.60}"
VM_MODEL="${VM_MODEL:-none}"
VM_COEFF="${VM_COEFF:-0.5}"
WALL_MODEL="${WALL_MODEL:-none}"
WALL_CW1="${WALL_CW1:--0.01}"
WALL_CW2="${WALL_CW2:-0.05}"
HOLE_DIAMETER_M="${HOLE_DIAMETER_M:-0.0002}"
UG_MPS="${UG_MPS:-0.002}"
WIDTH_M="${WIDTH_M:-0.10}"
HEIGHT_M="${HEIGHT_M:-0.50}"
DEPTH_M="${DEPTH_M:-0.05}"
CELLS_X="${CELLS_X:-12}"
CELLS_Y="${CELLS_Y:-60}"
CELLS_Z="${CELLS_Z:-2}"
END_TIME_S="${END_TIME_S:-18}"
DELTA_T_S="${DELTA_T_S:-0.005}"
STARTUP_DELTA_T_S="${STARTUP_DELTA_T_S:-0.0005}"
WRITE_INTERVAL_S="${WRITE_INTERVAL_S:-3}"
FIELD_WRITE_INTERVAL_S="${FIELD_WRITE_INTERVAL_S:-1}"
AVG_START_S="${AVG_START_S:-10}"
AVG_END_S="${AVG_END_S:-15}"
ADJUST_TIME_STEP="${ADJUST_TIME_STEP:-yes}"
TARGET_MAX_CO="${TARGET_MAX_CO:-0.30}"
STARTUP_RAMP_S="${STARTUP_RAMP_S:-1.0}"
HOLDUP_WRITE_INTERVAL_S="${HOLDUP_WRITE_INTERVAL_S:-0.5}"
DYNAMIC_PROBE_INTERVAL_S="${DYNAMIC_PROBE_INTERVAL_S:-0.05}"
TIME_STEP_SCHEDULE="${TIME_STEP_SCHEDULE:-1.0:0.0010,4.0:0.0030,18.0:0.0050}"
METHOD_LABEL="${METHOD_LABEL:-URCAPA-TPBM-DAP thin-3D candidate}"
DISTRIBUTOR_SOURCE_MODE="${DISTRIBUTOR_SOURCE_MODE:-collapsed_uniform}"
SOURCE_CORE_FRACTION="${SOURCE_CORE_FRACTION:-0.34}"
SOURCE_EDGE_RATIO="${SOURCE_EDGE_RATIO:-0.70}"
SOURCE_SKEW="${SOURCE_SKEW:-0.00}"

PBM_NAME="${PBM_NAME:-bubbles}"
PBM_SIZE_GROUPS_M="${PBM_SIZE_GROUPS_M:-0.0023,0.0028,0.0033,0.0039,0.0046}"
PBM_PRIOR_MEDIAN_M="${PBM_PRIOR_MEDIAN_M:-0.00335}"
PBM_PRIOR_GEO_SIGMA="${PBM_PRIOR_GEO_SIGMA:-1.18}"
PBM_BREAKUP_MODEL="${PBM_BREAKUP_MODEL:-Laakkonen}"
PBM_BREAKUP_EFFICIENCY_MULTIPLIER="${PBM_BREAKUP_EFFICIENCY_MULTIPLIER:-0.95}"
PBM_COALESCENCE_MODEL="${PBM_COALESCENCE_MODEL:-CoulaloglouTavlarides}"
PBM_COALESCENCE_EFFICIENCY_MULTIPLIER="${PBM_COALESCENCE_EFFICIENCY_MULTIPLIER:-1.20}"

RUN_ID="${RUN_PREFIX}_$(timestamp)"

case "${CASE_KIND}" in
    validation)
        CASE_PARENT="${PROJECT_ROOT}/cases/lowfi/validation"
        METRICS_DIR="${PROJECT_ROOT}/results/validation"
        ;;
    sensitivity)
        CASE_PARENT="${PROJECT_ROOT}/cases/lowfi/sweeps"
        METRICS_DIR="${PROJECT_ROOT}/results/sensitivity"
        ;;
    novel)
        CASE_PARENT="${PROJECT_ROOT}/cases/novel/method_01"
        METRICS_DIR="${PROJECT_ROOT}/results/novel_methods"
        ;;
    *)
        echo "Unsupported CASE_KIND=${CASE_KIND}" >&2
        exit 1
        ;;
esac

CASE_DIR="${CASE_PARENT}/${RUN_ID}"
LOG_DIR="${PROJECT_ROOT}/logs/${RUN_ID}"
mkdir -p "${LOG_DIR}" "${METRICS_DIR}"

copy_case_tree "${PROJECT_ROOT}/cases/lowfi/base" "${CASE_DIR}"
reset_case_runtime_state "${CASE_DIR}"

python - <<'PY' "${CASE_DIR}" \
    "${WIDTH_M}" "${HEIGHT_M}" "${DEPTH_M}" \
    "${CELLS_X}" "${CELLS_Y}" "${CELLS_Z}" \
    "${END_TIME_S}" "${DELTA_T_S}" "${STARTUP_DELTA_T_S}" "${FIELD_WRITE_INTERVAL_S}" \
    "${UG_MPS}" "${HOLE_DIAMETER_M}" \
    "${DRAG_MODEL}" "${LIFT_MODEL}" "${LIFT_COEFF}" \
    "${TD_MODEL}" "${TD_SIGMA}" \
    "${VM_MODEL}" "${VM_COEFF}" "${WALL_MODEL}" "${WALL_CW1}" "${WALL_CW2}" \
    "${ADJUST_TIME_STEP}" "${TARGET_MAX_CO}" "${STARTUP_RAMP_S}" \
    "${HOLDUP_WRITE_INTERVAL_S}" "${DYNAMIC_PROBE_INTERVAL_S}" \
    "${TIME_STEP_SCHEDULE}" "${METHOD_LABEL}" \
    "${DISTRIBUTOR_SOURCE_MODE}" "${SOURCE_CORE_FRACTION}" "${SOURCE_EDGE_RATIO}" "${SOURCE_SKEW}" \
    "${DRAG_EXTRA_LIBS}" "${DRAG_A}" "${DRAG_DIAMETER_CLEAN_M}" "${DRAG_DIAMETER_CONTAMINATED_M}" \
    "${DRAG_SLIP_CLEAN_MPS}" "${DRAG_SLIP_CONTAMINATED_MPS}" "${DRAG_ALPHA_CONTAMINATED}" \
    "${DRAG_EOTVOS_CLEAN}" "${DRAG_EOTVOS_CONTAMINATED}" "${DRAG_WALL_BAND_FRACTION}" \
    "${DRAG_DISTRIBUTOR_DECAY_FRACTION}" "${DRAG_FREE_SURFACE_BAND_FRACTION}" \
    "${DRAG_CLEAN_LOWER_FRACTION}" "${DRAG_CONTAMINATED_UPPER_FRACTION}" \
    "${DRAG_CHI_GAIN}" "${DRAG_SHAPE_RESPONSE_SCALE}" "${DRAG_FILTER_STRENGTH}" \
    "${DRAG_FILTER_CELL_RATIO_THRESHOLD}" "${DRAG_FILTER_CELL_RATIO_FULL}" \
    "${PBM_NAME}" "${PBM_SIZE_GROUPS_M}" "${PBM_PRIOR_MEDIAN_M}" "${PBM_PRIOR_GEO_SIGMA}" \
    "${PBM_BREAKUP_MODEL}" "${PBM_BREAKUP_EFFICIENCY_MULTIPLIER}" \
    "${PBM_COALESCENCE_MODEL}" "${PBM_COALESCENCE_EFFICIENCY_MULTIPLIER}" \
    "${BIT_CMUB}"
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path


def write_text(path: Path, text: str) -> None:
    path.write_text(text)


def parse_csv_floats(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def vector_table(values: list[tuple[float, float]]) -> str:
    rows = " ".join(f"({time_value:g} (0 {velocity:g} 0))" for time_value, velocity in values)
    return f"table ({rows})"


def aspect_ratio_proxy(diameter: float) -> float:
    gravity = 9.81
    rho_l = 1000.0
    rho_g = 1.2
    sigma = 0.07
    eo = max(0.0, gravity * (rho_l - rho_g) * diameter**2 / sigma)
    return 1.0 + 0.163 * eo**0.757


def lognormal_pdf(diameter: float, median: float, geo_sigma: float) -> float:
    sigma_ln = math.log(max(geo_sigma, 1.0 + 1.0e-9))
    mu_ln = math.log(max(median, 1.0e-9))
    exponent = -((math.log(max(diameter, 1.0e-12)) - mu_ln) ** 2) / (2.0 * sigma_ln**2)
    return math.exp(exponent) / (max(diameter, 1.0e-12) * sigma_ln * math.sqrt(2.0 * math.pi))


def tabulated_distribution(
    size_groups: list[float],
    median: float,
    geo_sigma: float,
    count: int = 51,
) -> list[tuple[float, float]]:
    minimum = max(0.5 * min(size_groups), 1.0e-4)
    maximum = 1.35 * max(size_groups)
    diameters = [minimum + (maximum - minimum) * i / (count - 1) for i in range(count)]
    pdf = [lognormal_pdf(diameter, median, geo_sigma) for diameter in diameters]
    area = 0.0
    for index in range(len(diameters) - 1):
        area += 0.5 * (pdf[index] + pdf[index + 1]) * (diameters[index + 1] - diameters[index])
    normalised = [value / max(area, 1.0e-12) for value in pdf]
    return list(zip(diameters, normalised))


def representative_d32(distribution: list[tuple[float, float]]) -> float:
    numerator = 0.0
    denominator = 0.0
    for index in range(len(distribution) - 1):
        d0, p0 = distribution[index]
        d1, p1 = distribution[index + 1]
        interval = d1 - d0
        numerator += 0.5 * (p0 * d0**3 + p1 * d1**3) * interval
        denominator += 0.5 * (p0 * d0**2 + p1 * d1**2) * interval
    return numerator / max(denominator, 1.0e-12)


case_dir = Path(sys.argv[1])
width = float(sys.argv[2])
height = float(sys.argv[3])
depth = float(sys.argv[4])
cells_x = int(sys.argv[5])
cells_y = int(sys.argv[6])
cells_z = int(sys.argv[7])
end_time = float(sys.argv[8])
production_dt = float(sys.argv[9])
startup_dt = float(sys.argv[10])
write_interval = float(sys.argv[11])
ug = float(sys.argv[12])
hole_diameter = float(sys.argv[13])
drag_model = sys.argv[14]
lift_model = sys.argv[15]
lift_coeff = float(sys.argv[16])
td_model = sys.argv[17]
td_sigma = float(sys.argv[18])
vm_model = sys.argv[19]
vm_coeff = float(sys.argv[20])
wall_model = sys.argv[21]
wall_cw1 = float(sys.argv[22])
wall_cw2 = float(sys.argv[23])
adjust_time_step = sys.argv[24]
target_max_co = float(sys.argv[25])
startup_ramp = float(sys.argv[26])
holdup_write_interval = float(sys.argv[27])
dynamic_probe_interval = float(sys.argv[28])
time_step_schedule = sys.argv[29]
method_label = sys.argv[30]
distributor_source_mode = sys.argv[31]
source_core_fraction = float(sys.argv[32])
source_edge_ratio = float(sys.argv[33])
source_skew = float(sys.argv[34])
drag_extra_libs = [item.strip() for item in sys.argv[35].split(",") if item.strip()]
drag_a = float(sys.argv[36])
drag_diameter_clean = float(sys.argv[37])
drag_diameter_contaminated = float(sys.argv[38])
drag_slip_clean = float(sys.argv[39])
drag_slip_contaminated = float(sys.argv[40])
drag_alpha_contaminated = float(sys.argv[41])
drag_eotvos_clean = float(sys.argv[42])
drag_eotvos_contaminated = float(sys.argv[43])
drag_wall_band_fraction = float(sys.argv[44])
drag_distributor_decay_fraction = float(sys.argv[45])
drag_free_surface_band_fraction = float(sys.argv[46])
drag_clean_lower_fraction = float(sys.argv[47])
drag_contaminated_upper_fraction = float(sys.argv[48])
drag_chi_gain = float(sys.argv[49])
drag_shape_response_scale = float(sys.argv[50])
drag_filter_strength = float(sys.argv[51])
drag_filter_cell_ratio_threshold = float(sys.argv[52])
drag_filter_cell_ratio_full = float(sys.argv[53])
pbm_name = sys.argv[54]
size_groups = parse_csv_floats(sys.argv[55])
prior_median = float(sys.argv[56])
prior_geo_sigma = float(sys.argv[57])
breakup_model = sys.argv[58]
breakup_efficiency = float(sys.argv[59])
coalescence_model = sys.argv[60]
coalescence_efficiency = float(sys.argv[61])
bit_cmub = float(sys.argv[62])

if cells_z < 2:
    raise RuntimeError("URCAPA-TPBM-DAP is restricted to thin-3D cases with at least two spanwise cells.")
if len(size_groups) < 3:
    raise RuntimeError("Population-balance transport requires at least three size groups.")

gas_velocity = 2.0 * ug
mid_x = 0.5 * width
mid_z = 0.5 * depth
distribution = tabulated_distribution(size_groups, prior_median, prior_geo_sigma)
prior_d32 = representative_d32(distribution)
shape_factor = aspect_ratio_proxy(prior_d32)

source_core_fraction = min(max(source_core_fraction, 0.20), 0.80)
source_edge_ratio = min(max(source_edge_ratio, 0.10), 1.20)
source_skew = min(max(source_skew, -0.45), 0.45)
use_reduced_source_map = distributor_source_mode == "reduced_multi_source"

side_width = 0.5 * width * (1.0 - source_core_fraction)
left_break = side_width
right_break = width - side_width
raw_intensities = [
    source_edge_ratio * (1.0 - source_skew),
    1.0,
    source_edge_ratio * (1.0 + source_skew),
]
patch_widths = [side_width, width * source_core_fraction, side_width]
throughput_scale = gas_velocity * width / max(
    sum(width_value * intensity for width_value, intensity in zip(patch_widths, raw_intensities)),
    1.0e-9,
)
source_patch_velocities = {
    "left": throughput_scale * raw_intensities[0],
    "center": throughput_scale * raw_intensities[1],
    "right": throughput_scale * raw_intensities[2],
}
source_nonuniformity_index = (
    abs(source_patch_velocities["center"] - source_patch_velocities["left"])
    + abs(source_patch_velocities["center"] - source_patch_velocities["right"])
) / max(source_patch_velocities["center"], 1.0e-9)


def distribute_cells(total: int, fractions: list[float]) -> list[int]:
    raw = [max(1.0, total * fraction) for fraction in fractions]
    counts = [max(1, int(math.floor(value))) for value in raw]
    while sum(counts) < total:
        deficits = [value - count for value, count in zip(raw, counts)]
        counts[max(range(len(deficits)), key=lambda index: deficits[index])] += 1
    while sum(counts) > total:
        surpluses = [count - value if count > 1 else -1.0e9 for value, count in zip(raw, counts)]
        counts[max(range(len(surpluses)), key=lambda index: surpluses[index])] -= 1
    return counts

for source_name, target_name in (
    ("constant/physicalProperties.air", "constant/physicalProperties.air"),
    ("constant/momentumTransport.air", "constant/momentumTransport.air"),
    ("constant/physicalProperties.water", "constant/physicalProperties.water"),
    ("constant/momentumTransport.water", "constant/momentumTransport.water"),
    ("0/T.air", "0/T.air"),
    ("0/U.air", "0/U.air"),
    ("0/alpha.air.orig", "0/alpha.air.orig"),
    ("0/alpha.water.orig", "0/alpha.water.orig"),
):
    source = case_dir / source_name
    target = case_dir / target_name
    if source != target and source.exists():
        shutil.copyfile(source, target)

for stale in case_dir.glob("0/f*.air"):
    stale.unlink()

p_rgh = case_dir / "0" / "p_rgh"
write_text(
    p_rgh,
    """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       volScalarField;
    object      p_rgh;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions          [1 -1 -2 0 0 0 0];

internalField       uniform 1e5;

boundaryField
{
    inlet
    {
        type            fixedFluxPressure;
        value           $internalField;
    }
    outlet
    {
        type            prghTotalPressure;
        p0              $internalField;
        U               U.air;
        phi             phi.air;
        rho             rho.air;
        value           $internalField;
    }
    walls
    {
        type            fixedFluxPressure;
        value           $internalField;
    }
}

// ************************************************************************* //
""",
)

size_group_block = "\n".join(f"            {{ dSph {diameter:g}; }}" for diameter in size_groups)
phase_properties = case_dir / "constant" / "phaseProperties"
write_text(
    phase_properties,
    f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "constant";
    object      phaseProperties;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

phases          (air water);

populationBalances ({pbm_name});

referencePhase  water;

air
{{
    type            pureIsothermalPhaseModel;

    diameterModel   velocityGroup;
    velocityGroupCoeffs
    {{
        populationBalance {pbm_name};

        shapeModel      spherical;

        sizeGroups
        (
{size_group_block}
        );
    }}

    residualAlpha   1e-6;
}}

water
{{
    type            pureIsothermalPhaseModel;

    diameterModel   constant;
    constantCoeffs
    {{
        d               1e-4;
    }}

    residualAlpha   1e-6;
}}

blending
{{
    default
    {{
        type            linear;
        minFullyContinuousAlpha.air 0.7;
        minPartlyContinuousAlpha.air 0.3;
        minFullyContinuousAlpha.water 0.7;
        minPartlyContinuousAlpha.water 0.3;
    }}
}}

surfaceTension
{{
    air_water
    {{
        type            constant;
        sigma           0.07;
    }}
}}

populationBalanceCoeffs
{{
    {pbm_name}
    {{
        continuousPhase water;

        coalescenceModels
        (
            {coalescence_model}
            {{
                C1              {2.8 * coalescence_efficiency:g};
            }}
        );

        binaryBreakupModels
        ();

        breakupModels
        (
            {breakup_model}
            {{
                C1                              {2.25 * breakup_efficiency:g};
                C2                              0.04;
                C3                              0.01;
                daughterSizeDistributionModel   uniformBinary;
            }}
        );
    }}
}}

// ************************************************************************* //
""",
)

def optional_none_block(name: str) -> str:
    return f"""    {name}
    {{
        type            none;
    }}
"""


lift_block = (
    f"""    air_dispersedIn_water
    {{
        type            constantCoefficient;
        Cl              {lift_coeff:g};
    }}
"""
    if lift_model == "constantCoefficient"
    else f"""    air_dispersedIn_water
    {{
        type            Tomiyama;
        aspectRatio
        {{
            type        Wellek;
        }}
    }}
"""
    if lift_model == "Tomiyama"
    else optional_none_block("air_dispersedIn_water")
)
td_block = (
    f"""    air_dispersedIn_water
    {{
        type            Burns;
        sigma           {td_sigma:g};
    }}
"""
    if td_model == "Burns"
    else optional_none_block("air_dispersedIn_water")
)
vm_block = (
    f"""    air_dispersedIn_water
    {{
        type            constantCoefficient;
        Cvm             {vm_coeff:g};
    }}
"""
    if vm_model == "constantCoefficient"
    else optional_none_block("air_dispersedIn_water")
)
wall_block = (
    f"""    air_dispersedIn_water
    {{
        type            Antal;
        Cw1             {wall_cw1:g};
        Cw2             {wall_cw2:g};
    }}
"""
    if wall_model == "Antal"
    else f"""    air_dispersedIn_water
    {{
        type            Tomiyama;
        Cwd             [0 1 0 0 0 0 0] {wall_cw2:g};
    }}
"""
    if wall_model == "Tomiyama"
    else optional_none_block("air_dispersedIn_water")
)
drag_coeffs_block = ""
if drag_model == "contaminationMorphologyBlend":
    drag_coeffs_block = f"""        A               {drag_a:g};
        diameterClean   {drag_diameter_clean:g};
        diameterContaminated {drag_diameter_contaminated:g};
        slipClean       {drag_slip_clean:g};
        slipContaminated {drag_slip_contaminated:g};
        alphaContaminated {drag_alpha_contaminated:g};
        eotvosClean     {drag_eotvos_clean:g};
        eotvosContaminated {drag_eotvos_contaminated:g};
        wallBandFraction {drag_wall_band_fraction:g};
        distributorDecayFraction {drag_distributor_decay_fraction:g};
        freeSurfaceBandFraction {drag_free_surface_band_fraction:g};
        cleanLowerFraction {drag_clean_lower_fraction:g};
        contaminatedUpperFraction {drag_contaminated_upper_fraction:g};
        chiGain         {drag_chi_gain:g};
        shapeResponseScale {drag_shape_response_scale:g};
        filterStrength  {drag_filter_strength:g};
        filterCellRatioThreshold {drag_filter_cell_ratio_threshold:g};
        filterCellRatioFull {drag_filter_cell_ratio_full:g};
"""
drag_block = f"""    air_dispersedIn_water
    {{
        type            {drag_model};
{drag_coeffs_block}    }}
    water_dispersedIn_air
    {{
        type            {drag_model};
{drag_coeffs_block}    }}
"""

momentum_transfer = case_dir / "constant" / "momentumTransfer"
write_text(
    momentum_transfer,
    f"""FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "constant";
    object      momentumTransfer;
}}

drag
{{
{drag_block}
}}

virtualMass
{{
{vm_block}    water_dispersedIn_air
    {{
        type            none;
    }}
}}

lift
{{
{lift_block}    water_dispersedIn_air
    {{
        type            none;
    }}
}}

wallLubrication
{{
{wall_block}    water_dispersedIn_air
    {{
        type            none;
    }}
}}

turbulentDispersion
{{
{td_block}    water_dispersedIn_air
    {{
        type            none;
    }}
}}

// ************************************************************************* //
""",
)

heat_transfer = case_dir / "constant" / "heatTransfer"
write_text(
    heat_transfer,
    """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       dictionary;
    location    "constant";
    object      heatTransfer;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

blending
{
    type            linear;
    minPartlyContinuousAlpha.air 0;
    minFullyContinuousAlpha.air 1;
    minPartlyContinuousAlpha.water 0;
    minFullyContinuousAlpha.water 1;
}

air_dispersedIn_water
{
    type            RanzMarshall;
    residualAlpha   1e-4;
}

water_dispersedIn_air
{
    type            RanzMarshall;
    residualAlpha   1e-4;
}

// ************************************************************************* //
""",
)

momentum_transport_water = case_dir / "constant" / "momentumTransport.water"
write_text(
    momentum_transport_water,
    f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "constant";
    object      momentumTransport.water;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

simulationType  RAS;

RAS
{{
    model    kOmegaSSTSato;
    turbulence      on;
    printCoeffs     on;
    dispersedPhases (air);
    Cmub            {bit_cmub:g};
}}

// ************************************************************************* //
""",
)

block_mesh = case_dir / "system" / "blockMeshDict"
if use_reduced_source_map:
    cell_x_left, cell_x_center, cell_x_right = distribute_cells(
        cells_x,
        [side_width / width, source_core_fraction, side_width / width],
    )
    block_mesh_text = f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

convertToMeters 1;

vertices
(
    (0 0 0)
    ({left_break:g} 0 0)
    ({right_break:g} 0 0)
    ({width:g} 0 0)
    (0 {height:g} 0)
    ({left_break:g} {height:g} 0)
    ({right_break:g} {height:g} 0)
    ({width:g} {height:g} 0)
    (0 0 {depth:g})
    ({left_break:g} 0 {depth:g})
    ({right_break:g} 0 {depth:g})
    ({width:g} 0 {depth:g})
    (0 {height:g} {depth:g})
    ({left_break:g} {height:g} {depth:g})
    ({right_break:g} {height:g} {depth:g})
    ({width:g} {height:g} {depth:g})
);

blocks
(
    hex (0 1 5 4 8 9 13 12) ({cell_x_left} {cells_y} {cells_z}) simpleGrading (1 1 1)
    hex (1 2 6 5 9 10 14 13) ({cell_x_center} {cells_y} {cells_z}) simpleGrading (1 1 1)
    hex (2 3 7 6 10 11 15 14) ({cell_x_right} {cells_y} {cells_z}) simpleGrading (1 1 1)
);

defaultPatch
{{
    type patch;
}}

boundary
(
    inlet
    {{
        type patch;
        faces
        (
            (1 9 8 0)
            (2 10 9 1)
            (3 11 10 2)
        );
    }}

    outlet
    {{
        type patch;
        faces
        (
            (4 12 13 5)
            (5 13 14 6)
            (6 14 15 7)
        );
    }}

    walls
    {{
        type wall;
        faces
        (
            (0 8 12 4)
            (7 15 11 3)
            (0 4 5 1)
            (1 5 6 2)
            (2 6 7 3)
            (8 9 13 12)
            (9 10 14 13)
            (10 11 15 14)
        );
    }}
);

// ************************************************************************* //
"""
else:
    block_mesh_text = f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

convertToMeters 1;

vertices
(
    (0 0 0)
    ({width} 0 0)
    ({width} {height} 0)
    (0 {height} 0)
    (0 0 {depth})
    ({width} 0 {depth})
    ({width} {height} {depth})
    (0 {height} {depth})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({cells_x} {cells_y} {cells_z}) simpleGrading (1 1 1)
);

defaultPatch
{{
    type patch;
}}

boundary
(
    inlet
    {{
        type patch;
        faces
        (
            (1 5 4 0)
        );
    }}

    outlet
    {{
        type patch;
        faces
        (
            (3 7 6 2)
        );
    }}

    walls
    {{
        type wall;
        faces
        (
            (0 4 7 3)
            (2 6 5 1)
            (0 1 2 3)
            (4 5 6 7)
        );
    }}
);

// ************************************************************************* //
"""
write_text(block_mesh, block_mesh_text)

set_fields = case_dir / "system" / "setFieldsDict"
write_text(
    set_fields,
    f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "system";
    object      setFieldsDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

defaultValues
{{
    alpha.water 1;
    alpha.air   0;
}}

zones
{{
    liquidColumn
    {{
        type        box;

        box         (0 0 -0.1) ({width} {height} 0.1);

        values
        {{
            alpha.water 1;
            alpha.air   0;
        }}
    }}
}}

// ************************************************************************* //
""",
)

ramp_times = [(0.0, 0.0)]
candidate_ramp_times = []
if startup_ramp > 0.0:
    candidate_ramp_times.append((startup_ramp, gas_velocity))
candidate_ramp_times.append((min(end_time, max(startup_ramp, 0.0) + max(startup_dt, 1.0e-3)), gas_velocity))
candidate_ramp_times.append((end_time, gas_velocity))
for time_value, velocity_value in candidate_ramp_times:
    if time_value <= ramp_times[-1][0] + 1.0e-12:
        ramp_times[-1] = (max(ramp_times[-1][0], time_value), velocity_value)
    else:
        ramp_times.append((time_value, velocity_value))
gas_velocity_value = vector_table(ramp_times)

extra_lib_lines = ""
if drag_extra_libs:
    libs_entries = " ".join(f'"{name}"' for name in drag_extra_libs)
    extra_lib_lines = f"libs            ({libs_entries});\n\n"

control = case_dir / "system" / "controlDict"
write_text(
    control,
    f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

solver          multiphaseEuler;
{extra_lib_lines}startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time:g};
deltaT          {startup_dt:g};

writeControl    runTime;
writeInterval   {write_interval:g};
purgeWrite      0;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable yes;
adjustTimeStep  {adjust_time_step};
maxCo           {target_max_co:g};
maxDeltaT       {production_dt:g};

// ************************************************************************* //
""",
    )

fv_solution = case_dir / "system" / "fvSolution"
write_text(
    fv_solution,
    f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSolution;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

solvers
{{
    "alpha.*"
    {{
        nCorrectors     1;
        nSubCycles      2;
    }}

    {pbm_name}
    {{
        nCorrectors          1;
        tolerance            1e-4;
        scale                true;
        solveOnFinalIterOnly true;
        sourceUpdateInterval 1;
    }}

    p_rgh
    {{
        solver          GAMG;
        smoother        DIC;
        tolerance       1e-8;
        relTol          0;
    }}

    p_rghFinal
    {{
        $p_rgh;
        relTol          0;
    }}

    "U.*"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-5;
        relTol          0;
        minIter         1;
    }}

    "(k|omega).*"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0;
        minIter         1;
    }}

    "e.*"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0;
        minIter         1;
    }}

    "f.*"
    {{
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-6;
        relTol          0;
    }}

    yPsi
    {{
        solver          PCG;
        preconditioner  none;
        tolerance       1e-10;
        relTol          0;
    }}

    yPsiFinal
    {{
        $yPsi;
        relTol          0;
    }}
}}

PIMPLE
{{
    nOuterCorrectors 3;
    nCorrectors      1;
    nNonOrthogonalCorrectors 0;

    faceMomentum        no;
    VmDdtCorrection     yes;
    dragCorrection      yes;
}}

relaxationFactors
{{
    equations
    {{
        ".*"            1;
    }}
}}

// ************************************************************************* //
""",
)

fv_schemes = case_dir / "system" / "fvSchemes"
write_text(
    fv_schemes,
    """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSchemes;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

ddtSchemes
{
    default         Euler;
}

gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    default                     none;

    div(phi,alpha)              Gauss vanLeer;
    div(phir,alpha,alpha)       Gauss vanLeer;

    div(alphaRhoPhi,U)          Gauss limitedLinearV 1;
    div(phi,U)                  Gauss limitedLinearV 1;

    "div\\(alphaRhoPhi,(h|e)\\)"          Gauss limitedLinear 1;
    "div\\(alphaRhoPhi,(k|omega)\\)"      Gauss limitedLinear 1;
    div(alphaRhoPhi,K)          Gauss limitedLinear 1;
    div(alphaRhoPhi,(p|rho))    Gauss limitedLinear 1;
    "div\\(alphaPhi,f.*\\)"     Gauss limitedLinear 1;

    div((((alpha*rho)*nuEff)*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear uncorrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         uncorrected;
}

wallDist
{
    method          Poisson;
    nRequired       true;
}

// ************************************************************************* //
""",
)

if use_reduced_source_map:
    source_profile_block = f"""        type            codedFixedValue;
        value           uniform (0 0 0);
        name            reducedMultiSourceDistributor;
        code
        #{{ 
            const fvPatch& boundaryPatch = patch();
            vectorField values(boundaryPatch.size(), vector::zero);
            const scalarField xField = boundaryPatch.Cf().component(vector::X);
            const scalar timeValue = this->db().time().value();
            scalar ramp = 1.0;
            if ({startup_ramp:g} > SMALL)
            {{
                ramp = min(1.0, timeValue / {startup_ramp:g});
            }}
            forAll(values, faceI)
            {{
                scalar Uy = {source_patch_velocities['center']:.12g};
                if (xField[faceI] < {left_break:.12g})
                {{
                    Uy = {source_patch_velocities['left']:.12g};
                }}
                else if (xField[faceI] > {right_break:.12g})
                {{
                    Uy = {source_patch_velocities['right']:.12g};
                }}
                values[faceI] = vector(0, ramp*Uy, 0);
            }}
            operator==(values);
        #}};
"""
else:
    source_profile_block = f"""        type            uniformFixedValue;
        uniformValue    {gas_velocity_value};
        value           uniform (0 0 0);
"""

u_air = case_dir / "0" / "U.air"
write_text(
    u_air,
    f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       volVectorField;
    object      U.air;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [0 1 -1 0 0 0 0];

internalField   uniform (0 0 0);

boundaryField
{{
    inlet
    {{
{source_profile_block}    }}
    outlet
    {{
        type            pressureInletOutletVelocity;
        phi             phi.air;
        value           uniform (0 0 0);
    }}
    walls
    {{
        type            fixedValue;
        value           uniform (0 0 0);
    }}
}}

// ************************************************************************* //
""",
)

alpha_air_orig = case_dir / "0" / "alpha.air.orig"
write_text(
    alpha_air_orig,
    """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       volScalarField;
    location    "0";
    object      alpha.air;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [];

internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            fixedValue;
        value           uniform 0.5;
    }
    outlet
    {
        type            inletOutlet;
        phi             phi.air;
        inletValue      uniform 0;
        value           uniform 0;
    }
    walls
    {
        type            zeroGradient;
    }
}

// ************************************************************************* //
""",
)
shutil.copyfile(alpha_air_orig, case_dir / "0" / "alpha.air")

for field_name, dimensions, internal_field, inlet_type, wall_type, wall_value in (
    ("k.water", "[0 2 -2 0 0 0 0]", "0.01", "fixedValue", "kqRWallFunction", "$internalField"),
    ("omega.water", "[0 0 -1 0 0 0 0]", "100", "fixedValue", "omegaWallFunction", "$internalField"),
    ("nut.water", "[0 2 -1 0 0 0 0]", "1e-4", "calculated", "nutkWallFunction", "$internalField"),
    ("alphat.water", "[1 -1 -1 0 0 0 0]", "0", "calculated", "compressible::alphatWallFunction", "$internalField"),
):
    interpolation_line = "        interpolationScheme cell;\n" if inlet_type == "mappedInternalValue" else ""
    wall_extra = "        Prt             0.85;\n" if field_name == "alphat.water" else ""
    write_text(
        case_dir / "0" / field_name,
        f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       volScalarField;
    object      {field_name};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      {dimensions};

internalField   uniform {internal_field};

boundaryField
{{
    inlet
    {{
        type            {inlet_type};
{interpolation_line}        value           uniform {internal_field};
    }}

    outlet
    {{
        type            zeroGradient;
    }}

    walls
    {{
        type            {wall_type};
{wall_extra}        value           {wall_value};
    }}
}}

// ************************************************************************* //
""",
    )

distribution_text = "(\n" + "\n".join(f"    ({diameter:g} {density:.12g})" for diameter, density in distribution) + "\n)\n"
distribution_file = case_dir / "constant" / "initialDistribution.air"
write_text(distribution_file, distribution_text)

for object_name, default_value in (("f0.air", 1.0), ("fDefault.air", 0.0)):
    write_text(
        case_dir / "0" / object_name,
        f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       volScalarField;
    location    "0";
    object      {object_name};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [];

internalField   uniform {default_value:g};

boundaryField
{{
    inlet
    {{
        type            distributionSizeGroup;
        distribution
        {{
            type                tabulatedDensity;
            Q                   3;
            file                "constant/initialDistribution.air";
        }}
        value           $internalField;
    }}
    outlet
    {{
        type            zeroGradient;
    }}
    walls
    {{
        type            zeroGradient;
    }}
}}

// ************************************************************************* //
""",
    )

pbm_setter = case_dir / "system" / "populationBalanceSetSizeDistribution"
write_text(
    pbm_setter,
    f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/

type                populationBalanceSetSizeDistribution;
libs                ("libmultiphaseEulerFunctionObjects.so");

populationBalance   {pbm_name};

distribution
{{
    type                tabulatedDensity;
    Q                   3;
    file                "constant/initialDistribution.air";
}}

writeControl        writeTime;

// ************************************************************************* //
""",
)

probe_locations = [
    ("left_low", (0.005, 0.10, mid_z)),
    ("left_mid", (0.005, 0.25, mid_z)),
    ("left_high", (0.005, 0.40, mid_z)),
    ("right_low", (width - 0.005, 0.10, mid_z)),
    ("right_mid", (width - 0.005, 0.25, mid_z)),
    ("right_high", (width - 0.005, 0.40, mid_z)),
]
gas_signal_locations = [
    ("gas_left", (0.025, 0.25, mid_z)),
    ("gas_center", (0.050, 0.25, mid_z)),
    ("gas_right", (0.075, 0.25, mid_z)),
]
pressure_probe_locations = "\n".join(
    f"        ({x:g} {y:g} {z:g})"
    for _, (x, y, z) in probe_locations
)
gas_probe_locations = "\n".join(
    f"        ({x:g} {y:g} {z:g})"
    for _, (x, y, z) in gas_signal_locations
)
size_group_fields = " ".join(f"f{i}.air" for i in range(len(size_groups)))

functions = case_dir / "system" / "functions"
write_text(
    functions,
    f"""FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "system";
    object      functions;
}}

gasHoldup_air
{{
    type            volFieldValue;
    libs            ("libfieldFunctionObjects.so");
    log             yes;
    writeFields     false;
    writeControl    runTime;
    writeInterval   {holdup_write_interval:g};
    cellZone        all;
    operation       volAverage;
    fields          (alpha.air);
}}

pressureProbes
{{
    type            probes;
    libs            ("libsampling.so");
    fields          (p);
    executeControl  runTime;
    executeInterval {dynamic_probe_interval:g};
    writeControl    runTime;
    writeInterval   {dynamic_probe_interval:g};
    probeLocations
    (
{pressure_probe_locations}
    );
}}

gasSignalProbes
{{
    type            probes;
    libs            ("libsampling.so");
    fields          (alpha.air);
    executeControl  runTime;
    executeInterval {dynamic_probe_interval:g};
    writeControl    runTime;
    writeInterval   {dynamic_probe_interval:g};
    probeLocations
    (
{gas_probe_locations}
    );
}}

// ************************************************************************* //
""",
)

sample = case_dir / "system" / "sample"
write_text(
    sample,
    f"""FoamFile
{{
    format          ascii;
    class           dictionary;
    location        "system";
    object          sample;
}}

type sets;
libs            ("libsampling.so");
interpolationScheme cellPointFace;
setFormat raw;

sets
(
    centerline
    {{
        type        lineFace;
        axis        y;
        start       ({mid_x:g} 0 {mid_z:g});
        end         ({mid_x:g} {height:g} {mid_z:g});
    }}
    crossSection_y0p10
    {{
        type        lineFace;
        axis        x;
        start       (0 0.10 {mid_z:g});
        end         ({width:g} 0.10 {mid_z:g});
    }}
    crossSection_y0p25
    {{
        type        lineFace;
        axis        x;
        start       (0 0.25 {mid_z:g});
        end         ({width:g} 0.25 {mid_z:g});
    }}
    crossSection_y0p40
    {{
        type        lineFace;
        axis        x;
        start       (0 0.40 {mid_z:g});
        end         ({width:g} 0.40 {mid_z:g});
    }}
);

fields
(
    alpha.air
    U.water
    {size_group_fields}
);

// ************************************************************************* //
""",
)

metadata = {
    "phase_mode": "pbm_transport",
    "gas_phase_names": ["air"],
    "gas_class_diameters_m": [prior_d32],
    "gas_class_fractions": [1.0],
    "spanwise_mode": "quasi3d",
    "method_label": method_label,
    "startup_ramp_s": startup_ramp,
    "startup_delta_t_s": startup_dt,
    "production_delta_t_s": production_dt,
    "time_step_schedule": time_step_schedule,
    "field_write_interval_s": write_interval,
    "holdup_write_interval_s": holdup_write_interval,
    "dynamic_probe_interval_s": dynamic_probe_interval,
    "lift_coefficients": [lift_coeff],
    "td_sigmas": [td_sigma],
    "wall_cw1": [wall_cw1],
    "wall_cw2": [wall_cw2],
    "shape_aspect_ratio_proxy": [shape_factor],
    "drag_model_configuration": {
        "type": drag_model,
        "extra_libs": drag_extra_libs,
        "A": drag_a,
        "diameter_clean_m": drag_diameter_clean,
        "diameter_contaminated_m": drag_diameter_contaminated,
        "slip_clean_m_per_s": drag_slip_clean,
        "slip_contaminated_m_per_s": drag_slip_contaminated,
        "alpha_contaminated": drag_alpha_contaminated,
        "eotvos_clean": drag_eotvos_clean,
        "eotvos_contaminated": drag_eotvos_contaminated,
        "wall_band_fraction": drag_wall_band_fraction,
        "distributor_decay_fraction": drag_distributor_decay_fraction,
        "free_surface_band_fraction": drag_free_surface_band_fraction,
        "clean_lower_fraction_of_ishii": drag_clean_lower_fraction,
        "contaminated_upper_fraction_of_ishii": drag_contaminated_upper_fraction,
        "chi_gain": drag_chi_gain,
        "shape_response_scale": drag_shape_response_scale,
        "filter_strength": drag_filter_strength,
        "filter_cell_ratio_threshold": drag_filter_cell_ratio_threshold,
        "filter_cell_ratio_full": drag_filter_cell_ratio_full,
    },
    "bubble_induced_turbulence": {
        "model": "kOmegaSSTSato",
        "Cmub": bit_cmub,
        "interpretation": "bounded Sato bubble-induced turbulence source coefficient used for auditable CCIB updates",
    },
    "pressure_probe_names": [name for name, _ in probe_locations],
    "pressure_probe_locations_m": [coords for _, coords in probe_locations],
    "gas_signal_probe_names": [name for name, _ in gas_signal_locations],
    "gas_signal_probe_locations_m": [coords for _, coords in gas_signal_locations],
    "distributor_model": {
        "source_mode": distributor_source_mode,
        "effective_core_fraction": source_core_fraction,
        "edge_to_core_velocity_ratio": source_edge_ratio,
        "left_right_skew": source_skew,
        "source_nonuniformity_index": source_nonuniformity_index,
        "source_breakpoints_m": [left_break, right_break],
        "patch_velocity_profile_m_per_s": source_patch_velocities,
    },
    "population_balance": {
        "enabled": True,
        "name": pbm_name,
        "size_groups_m": size_groups,
        "representative_d32_m": prior_d32,
        "prior_model": "tabulated_lognormal_number_density",
        "prior_median_m": prior_median,
        "prior_geometric_standard_deviation": prior_geo_sigma,
        "breakup_model": breakup_model,
        "breakup_efficiency_multiplier": breakup_efficiency,
        "coalescence_model": coalescence_model,
        "coalescence_efficiency_multiplier": coalescence_efficiency,
        "distribution_file": "constant/initialDistribution.air",
        "size_group_fields": [f"f{i}.air" for i in range(len(size_groups))],
    },
}
(case_dir / "case_metadata.json").write_text(json.dumps(metadata, indent=2))
PY

(
    cd "${CASE_DIR}"
    echo "Running blockMesh for ${RUN_ID}"
    blockMesh > "${LOG_DIR}/blockMesh.log" 2>&1
    echo "Running setFields for ${RUN_ID}"
    setFields > "${LOG_DIR}/setFields.log" 2>&1
    echo "Applying distributor-aware PBM prior for ${RUN_ID}"
    foamPostProcess -solver multiphaseEuler -func populationBalanceSetSizeDistribution > "${LOG_DIR}/pbm_init.log" 2>&1
    : > "${LOG_DIR}/foamRun.log"
    if [[ -n "${TIME_STEP_SCHEDULE}" ]]; then
        stage_start="0"
        stage_start_mode="startTime"
        IFS=',' read -r -a stage_specs <<< "${TIME_STEP_SCHEDULE}"
        for stage_spec in "${stage_specs[@]}"; do
            stage_end="${stage_spec%%:*}"
            stage_max_dt="${stage_spec##*:}"
            python - <<'PY' "${CASE_DIR}/system/controlDict" \
                "${stage_start_mode}" "${stage_start}" "${stage_end}" "${stage_max_dt}" "${FIELD_WRITE_INTERVAL_S}"
from pathlib import Path
import re
import sys

control_dict = Path(sys.argv[1])
start_from = sys.argv[2]
start_time = sys.argv[3]
end_time = sys.argv[4]
max_dt = sys.argv[5]
base_write_interval = float(sys.argv[6])
segment_duration = float(end_time) - float(start_time)
stage_write_interval = min(base_write_interval, max(segment_duration, float(max_dt)))
text = control_dict.read_text()
replacements = {
    r"startFrom\s+\w+;": f"startFrom       {start_from};",
    r"startTime\s+[0-9.eE+-]+;": f"startTime       {start_time};",
    r"endTime\s+[0-9.eE+-]+;": f"endTime         {end_time};",
    r"deltaT\s+[0-9.eE+-]+;": f"deltaT          {max_dt};",
    r"writeInterval\s+[0-9.eE+-]+;": f"writeInterval   {stage_write_interval:g};",
    r"maxDeltaT\s+[0-9.eE+-]+;": f"maxDeltaT       {max_dt};",
}
for pattern, replacement in replacements.items():
    text = re.sub(pattern, replacement, text)
control_dict.write_text(text)
PY
            printf 'Running foamRun segment for %s to %ss with maxDeltaT=%ss\n' \
                "${RUN_ID}" "${stage_end}" "${stage_max_dt}" >> "${LOG_DIR}/foamRun.log"
            nice -n 10 foamRun >> "${LOG_DIR}/foamRun.log" 2>&1
            stage_start="${stage_end}"
            stage_start_mode="latestTime"
        done
    else
        echo "Running foamRun for ${RUN_ID}"
        nice -n 10 foamRun > "${LOG_DIR}/foamRun.log" 2>&1
    fi
    echo "Running sample post-processing for ${RUN_ID}"
    postProcess -func sample > "${LOG_DIR}/sample.log" 2>&1
)

python - <<'PY' "${CASE_DIR}" "${PROJECT_ROOT}" "${RUN_ID}" "${CASE_KIND}" \
    "${UG_MPS}" "${HOLE_DIAMETER_M}" "${DRAG_MODEL}" "${LIFT_MODEL}" "${TD_MODEL}" "${VM_MODEL}" "${WALL_MODEL}" \
    "${AVG_START_S}" "${AVG_END_S}" "${STARTUP_DELTA_T_S}" "${DELTA_T_S}" "${END_TIME_S}" \
    "${WIDTH_M}" "${HEIGHT_M}" "${DEPTH_M}" "${CELLS_X}" "${CELLS_Y}" "${CELLS_Z}" \
    "${LOG_DIR}" "${STARTUP_RAMP_S}" "${METHOD_LABEL}" "${TIME_STEP_SCHEDULE}" \
    "${DISTRIBUTOR_SOURCE_MODE}" "${SOURCE_CORE_FRACTION}" "${SOURCE_EDGE_RATIO}" "${SOURCE_SKEW}"
from __future__ import annotations

import json
import sys
from pathlib import Path

case_dir = Path(sys.argv[1])
project_root = Path(sys.argv[2])
run_id = sys.argv[3]
case_kind = sys.argv[4]
metadata = json.loads((case_dir / "case_metadata.json").read_text())

history_source = str((case_dir / "postProcessing" / "gasHoldup_air" / "0" / "volFieldValue.dat").relative_to(project_root))

payload = {
    "run_id": run_id,
    "case_name": case_kind,
    "case_dir": str(case_dir.relative_to(project_root)),
    "solver_path": "foamRun -solver multiphaseEuler",
    "superficial_gas_velocity_m_per_s": float(sys.argv[5]),
    "hole_diameter_m": float(sys.argv[6]),
    "bubble_diameter_m": float(metadata["population_balance"]["representative_d32_m"]),
    "drag_model": sys.argv[7],
    "lift_model": sys.argv[8],
    "turbulent_dispersion_model": sys.argv[9],
    "virtual_mass_model": sys.argv[10],
    "wall_lubrication_model": sys.argv[11],
    "averaging_window_s": [float(sys.argv[12]), float(sys.argv[13])],
    "startup_delta_t_s": float(sys.argv[14]),
    "delta_t_s": float(sys.argv[15]),
    "end_time_s": float(sys.argv[16]),
    "geometry_m": {
        "width": float(sys.argv[17]),
        "height": float(sys.argv[18]),
        "depth": float(sys.argv[19]),
    },
    "mesh_cells": [int(sys.argv[20]), int(sys.argv[21]), int(sys.argv[22])],
    "phase_mode": metadata["phase_mode"],
    "startup_ramp_s": float(sys.argv[24]),
    "gas_class_diameters_input": ",".join(str(value) for value in metadata["population_balance"]["size_groups_m"]),
    "gas_class_fractions_input": "transported_population_balance",
    "method_label": sys.argv[25],
    "time_step_schedule": sys.argv[26],
    "distributor_source_mode": sys.argv[27],
    "source_core_fraction": float(sys.argv[28]),
    "source_edge_ratio": float(sys.argv[29]),
    "source_skew": float(sys.argv[30]),
    "gas_phase_names": metadata["gas_phase_names"],
    "gas_class_diameters_m": metadata["gas_class_diameters_m"],
    "gas_class_fractions": metadata["gas_class_fractions"],
    "spanwise_mode": metadata["spanwise_mode"],
    "lift_coefficients": metadata["lift_coefficients"],
    "turbulent_dispersion_sigmas": metadata["td_sigmas"],
    "wall_cw1": metadata["wall_cw1"],
    "wall_cw2": metadata["wall_cw2"],
    "shape_aspect_ratio_proxy": metadata["shape_aspect_ratio_proxy"],
    "history_sources": {"air": history_source},
    "history_source": history_source,
    "sample_base_dir": str((case_dir / "postProcessing" / "sample").relative_to(project_root)),
    "foam_log": str((Path(sys.argv[23]) / "foamRun.log").relative_to(project_root)),
    "pressure_probe_dir": str((case_dir / "postProcessing" / "pressureProbes").relative_to(project_root)),
    "pressure_probe_names": metadata["pressure_probe_names"],
    "pressure_probe_locations_m": metadata["pressure_probe_locations_m"],
    "gas_signal_probe_dir": str((case_dir / "postProcessing" / "gasSignalProbes").relative_to(project_root)),
    "gas_signal_probe_names": metadata["gas_signal_probe_names"],
    "gas_signal_probe_locations_m": metadata["gas_signal_probe_locations_m"],
    "dynamic_probe_interval_s": metadata["dynamic_probe_interval_s"],
    "distributor_model": metadata["distributor_model"],
    "drag_model_configuration": metadata["drag_model_configuration"],
    "population_balance": metadata["population_balance"],
}

payload_path = project_root / "results" / "processed" / f"{run_id}_prediction.json"
payload_path.write_text(json.dumps(payload, indent=2))
print(payload_path)
PY

python "${PROJECT_ROOT}/scripts/benchmark_digitize.py" \
    --output-dir "${PROJECT_ROOT}/literature/extracted_data"

python "${PROJECT_ROOT}/scripts/compute_validation_metrics.py" \
    --prediction "${PROJECT_ROOT}/results/processed/${RUN_ID}_prediction.json" \
    --reference-dir "${PROJECT_ROOT}/literature/extracted_data" \
    --output "${PROJECT_ROOT}/results/processed/${RUN_ID}_analysis.json" \
    --metrics "${METRICS_DIR}/${RUN_ID}_metrics.json"

python "${PROJECT_ROOT}/scripts/summarize_runs.py" \
    --manifest "${PROJECT_ROOT}/results/summaries/${RUN_ID}.json" \
    --payload "${PROJECT_ROOT}/results/processed/${RUN_ID}_analysis.json"

printf '%s\n' "${RUN_ID}" > "${PROJECT_ROOT}/results/summaries/latest_${CASE_KIND}_run.txt"
printf '%s\n' "${RUN_ID}"
