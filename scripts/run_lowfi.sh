#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/utils/common.sh"

activate_project_env
ensure_layout
require_single_run_guard

RUN_PREFIX="${RUN_PREFIX:-lowfi_benchmark}"
CASE_KIND="${CASE_KIND:-validation}"
PHASE_MODE="${PHASE_MODE:-monodisperse}"
DRAG_MODEL="${DRAG_MODEL:-SchillerNaumann}"
LIFT_MODEL="${LIFT_MODEL:-none}"
LIFT_COEFF="${LIFT_COEFF:-0.10}"
CLASS_LIFT_COEFFS="${CLASS_LIFT_COEFFS:-}"
TD_MODEL="${TD_MODEL:-none}"
TD_SIGMA="${TD_SIGMA:-1.0}"
CLASS_TD_SIGMAS="${CLASS_TD_SIGMAS:-}"
VM_MODEL="${VM_MODEL:-none}"
VM_COEFF="${VM_COEFF:-0.5}"
WALL_MODEL="${WALL_MODEL:-none}"
WALL_CW1="${WALL_CW1:--0.01}"
WALL_CW2="${WALL_CW2:-0.05}"
CLASS_WALL_CW1S="${CLASS_WALL_CW1S:-}"
CLASS_WALL_CW2S="${CLASS_WALL_CW2S:-}"
MOBILITY_CORRECTION="${MOBILITY_CORRECTION:-0.0}"
BUBBLE_DIAMETER_M="${BUBBLE_DIAMETER_M:-0.0012}"
GAS_CLASS_DIAMETERS_M="${GAS_CLASS_DIAMETERS_M:-}"
GAS_CLASS_FRACTIONS="${GAS_CLASS_FRACTIONS:-}"
HOLE_DIAMETER_M="${HOLE_DIAMETER_M:-0.0002}"
UG_MPS="${UG_MPS:-0.002}"
WIDTH_M="${WIDTH_M:-0.10}"
HEIGHT_M="${HEIGHT_M:-0.50}"
DEPTH_M="${DEPTH_M:-0.05}"
CELLS_X="${CELLS_X:-20}"
CELLS_Y="${CELLS_Y:-100}"
CELLS_Z="${CELLS_Z:-1}"
END_TIME_S="${END_TIME_S:-40}"
DELTA_T_S="${DELTA_T_S:-0.005}"
STARTUP_DELTA_T_S="${STARTUP_DELTA_T_S:-0.0005}"
WRITE_INTERVAL_S="${WRITE_INTERVAL_S:-5}"
FIELD_WRITE_INTERVAL_S="${FIELD_WRITE_INTERVAL_S:-${WRITE_INTERVAL_S}}"
AVG_START_S="${AVG_START_S:-20}"
AVG_END_S="${AVG_END_S:-${END_TIME_S}}"
ADJUST_TIME_STEP="${ADJUST_TIME_STEP:-yes}"
TARGET_MAX_CO="${TARGET_MAX_CO:-0.4}"
STARTUP_RAMP_S="${STARTUP_RAMP_S:-1.0}"
HOLDUP_WRITE_INTERVAL_S="${HOLDUP_WRITE_INTERVAL_S:-0.5}"
DYNAMIC_PROBE_INTERVAL_S="${DYNAMIC_PROBE_INTERVAL_S:-0.05}"
TIME_STEP_SCHEDULE="${TIME_STEP_SCHEDULE:-}"
METHOD_LABEL="${METHOD_LABEL:-}"
DISTRIBUTOR_SOURCE_MODE="${DISTRIBUTOR_SOURCE_MODE:-collapsed_uniform}"
SOURCE_CORE_FRACTION="${SOURCE_CORE_FRACTION:-0.34}"
SOURCE_EDGE_RATIO="${SOURCE_EDGE_RATIO:-0.70}"
SOURCE_SKEW="${SOURCE_SKEW:-0.00}"

if [[ "${PHASE_MODE}" == "fixed_poly2" && -z "${GAS_CLASS_DIAMETERS_M}" ]]; then
    GAS_CLASS_DIAMETERS_M="0.0015,0.0035"
    GAS_CLASS_FRACTIONS="0.35,0.65"
elif [[ "${PHASE_MODE}" == "fixed_poly3" && -z "${GAS_CLASS_DIAMETERS_M}" ]]; then
    GAS_CLASS_DIAMETERS_M="0.0012,0.0028,0.0048"
    GAS_CLASS_FRACTIONS="0.20,0.45,0.35"
fi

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
    "${UG_MPS}" "${BUBBLE_DIAMETER_M}" "${PHASE_MODE}" \
    "${GAS_CLASS_DIAMETERS_M}" "${GAS_CLASS_FRACTIONS}" \
    "${DRAG_MODEL}" "${LIFT_MODEL}" "${LIFT_COEFF}" \
    "${CLASS_LIFT_COEFFS}" \
    "${TD_MODEL}" "${TD_SIGMA}" "${CLASS_TD_SIGMAS}" \
    "${VM_MODEL}" "${VM_COEFF}" "${WALL_MODEL}" \
    "${WALL_CW1}" "${WALL_CW2}" "${CLASS_WALL_CW1S}" "${CLASS_WALL_CW2S}" \
    "${ADJUST_TIME_STEP}" "${TARGET_MAX_CO}" "${STARTUP_RAMP_S}" \
    "${HOLDUP_WRITE_INTERVAL_S}" "${DYNAMIC_PROBE_INTERVAL_S}" \
    "${TIME_STEP_SCHEDULE}" "${METHOD_LABEL}" "${MOBILITY_CORRECTION}" \
    "${DISTRIBUTOR_SOURCE_MODE}" "${SOURCE_CORE_FRACTION}" "${SOURCE_EDGE_RATIO}" "${SOURCE_SKEW}"
from pathlib import Path
import json
import math
import shutil
import sys


def optional_none_block(name: str) -> str:
    return f"""    {name}
    {{
        type            none;
    }}
"""


def parse_csv_floats(text: str) -> list[float]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    return [float(item) for item in values]


def expand_phase_values(csv_text: str, default_value: float, count: int) -> list[float]:
    if csv_text.strip():
        values = parse_csv_floats(csv_text)
        if len(values) == 1 and count > 1:
            values *= count
        if len(values) != count:
            raise RuntimeError(
                f"Expected either one value or {count} values, but received {len(values)}."
            )
        return values
    return [default_value] * count


def aspect_ratio_proxy(diameter: float) -> float:
    gravity = 9.81
    rho_l = 1000.0
    rho_g = 1.2
    sigma = 0.07
    eo = max(0.0, gravity * (rho_l - rho_g) * diameter**2 / sigma)
    return 1.0 + 0.163 * eo**0.757


def eotvos_number(diameter: float) -> float:
    gravity = 9.81
    rho_l = 1000.0
    rho_g = 1.2
    sigma = 0.07
    return max(0.0, gravity * (rho_l - rho_g) * diameter**2 / sigma)


def d32_from_fractions(diameters: list[float], fractions: list[float]) -> float:
    numerator = sum(fraction * diameter**3 for fraction, diameter in zip(fractions, diameters))
    denominator = sum(fraction * diameter**2 for fraction, diameter in zip(fractions, diameters))
    if denominator <= 0.0:
        return sum(diameters) / max(len(diameters), 1)
    return numerator / denominator


def vector_table(values: list[tuple[float, float]]) -> str:
    rows = " ".join(f"({time:g} (0 {velocity:g} 0))" for time, velocity in values)
    return f"table ({rows})"


def write_text(path: Path, text: str) -> None:
    path.write_text(text)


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
default_bubble_diameter = float(sys.argv[13])
phase_mode = sys.argv[14]
gas_class_diameters_arg = sys.argv[15]
gas_class_fractions_arg = sys.argv[16]
drag_model = sys.argv[17]
lift_model = sys.argv[18]
lift_coeff = float(sys.argv[19])
class_lift_coeffs_arg = sys.argv[20]
td_model = sys.argv[21]
td_sigma = float(sys.argv[22])
class_td_sigmas_arg = sys.argv[23]
vm_model = sys.argv[24]
vm_coeff = float(sys.argv[25])
wall_model = sys.argv[26]
wall_cw1 = float(sys.argv[27])
wall_cw2 = float(sys.argv[28])
class_wall_cw1s_arg = sys.argv[29]
class_wall_cw2s_arg = sys.argv[30]
adjust_time_step = sys.argv[31]
target_max_co = float(sys.argv[32])
startup_ramp = float(sys.argv[33])
holdup_write_interval = float(sys.argv[34])
dynamic_probe_interval = float(sys.argv[35])
time_step_schedule = sys.argv[36]
method_label = sys.argv[37]
mobility_correction = float(sys.argv[38])
distributor_source_mode = sys.argv[39]
source_core_fraction = float(sys.argv[40])
source_edge_ratio = float(sys.argv[41])
source_skew = float(sys.argv[42])

if cells_z < 1:
    raise RuntimeError("The spanwise cell count must be positive.")

gas_velocity = 2.0 * ug
mid_x = 0.5 * width
mid_z = 0.5 * depth
is_quasi3d = cells_z > 1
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

if phase_mode == "monodisperse":
    gas_names = ["air"]
    gas_diameters = [default_bubble_diameter]
    gas_fractions = [1.0]
elif phase_mode in {"fixed_poly2", "fixed_poly3", "fixed_polydisperse"}:
    gas_diameters = parse_csv_floats(gas_class_diameters_arg)
    gas_fractions = parse_csv_floats(gas_class_fractions_arg)
    if not gas_diameters or not gas_fractions:
        raise RuntimeError("Fixed-polydisperse mode requires class diameters and class fractions.")
    if len(gas_diameters) != len(gas_fractions):
        raise RuntimeError("Gas-class diameters and fractions must have the same length.")
    fraction_sum = sum(gas_fractions)
    if fraction_sum <= 0.0:
        raise RuntimeError("Gas-class fractions must sum to a positive value.")
    gas_fractions = [value / fraction_sum for value in gas_fractions]
    gas_names = [f"air{i + 1}" for i in range(len(gas_diameters))]
else:
    raise RuntimeError(f"Unsupported PHASE_MODE={phase_mode}")

lift_coeffs = expand_phase_values(class_lift_coeffs_arg, lift_coeff, len(gas_names))
td_sigmas = expand_phase_values(class_td_sigmas_arg, td_sigma, len(gas_names))
wall_cw1s = expand_phase_values(class_wall_cw1s_arg, wall_cw1, len(gas_names))
wall_cw2s = expand_phase_values(class_wall_cw2s_arg, wall_cw2, len(gas_names))
shape_factors = [aspect_ratio_proxy(diameter) for diameter in gas_diameters]
mobility_reference_diameter = d32_from_fractions(gas_diameters, gas_fractions)
reference_eotvos = max(eotvos_number(mobility_reference_diameter), 1.0e-9)
mobility_scales = []
for diameter in gas_diameters:
    raw_scale = 1.0 + mobility_correction * ((eotvos_number(diameter) / reference_eotvos) - 1.0)
    mobility_scales.append(float(min(1.35, max(0.75, raw_scale))))

lift_coeffs = [value * scale for value, scale in zip(lift_coeffs, mobility_scales)]
td_sigmas = [value * (1.0 + 0.5 * (scale - 1.0)) for value, scale in zip(td_sigmas, mobility_scales)]
wall_cw1s = [value * (1.0 + 0.5 * (scale - 1.0)) for value, scale in zip(wall_cw1s, mobility_scales)]
wall_cw2s = [value * (1.0 + 0.5 * (scale - 1.0)) for value, scale in zip(wall_cw2s, mobility_scales)]

for phase_name in gas_names:
    for source_name, target_name in (
        ("physicalProperties.air", f"physicalProperties.{phase_name}"),
        ("momentumTransport.air", f"momentumTransport.{phase_name}"),
        ("T.air", f"T.{phase_name}"),
    ):
        source = case_dir / "constant" / source_name if source_name.startswith("physicalProperties") or source_name.startswith("momentumTransport") else case_dir / "0" / source_name
        target = case_dir / "constant" / target_name if target_name.startswith("physicalProperties") or target_name.startswith("momentumTransport") else case_dir / "0" / target_name
        if phase_name == "air" and source == target:
            continue
        if source.exists():
            shutil.copyfile(source, target)
            if target_name.startswith("T."):
                text = target.read_text()
                text = text.replace("object      T.air;", f"object      T.{phase_name};")
                text = text.replace("phi             phi.air;", f"phi             phi.{phase_name};")
                target.write_text(text)

for stale in ("physicalProperties.air", "momentumTransport.air", "T.air", "U.air", "alpha.air", "alpha.air.orig"):
    path = (case_dir / "constant" / stale) if stale.startswith("physicalProperties") or stale.startswith("momentumTransport") else (case_dir / "0" / stale)
    if phase_mode != "monodisperse" and path.exists():
        path.unlink()

if phase_mode != "monodisperse":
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
        type            fixedFluxPressure;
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

phase_list = " ".join(gas_names + ["water"])
reference_phase = "water"

phase_sections = []
surface_tension_sections = []
for phase_name, diameter in zip(gas_names, gas_diameters):
    phase_sections.append(
        f"""{phase_name}
{{
    type            purePhaseModel;

    diameterModel   isothermal;
    isothermalCoeffs
    {{
        d0              {diameter:g};
        p0              1e5;
    }}

    residualAlpha   1e-6;
}}
"""
    )
    surface_tension_sections.append(
        f"""    {phase_name}_water
    {{
        type            constant;
        sigma           0.07;
    }}
"""
    )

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

phases          ({phase_list});

referencePhase  {reference_phase};

{''.join(phase_sections)}water
{{
    type            purePhaseModel;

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
{''.join(f'        minFullyContinuousAlpha.{phase_name} 0.7;\n        minPartlyContinuousAlpha.{phase_name} 0.3;\n' for phase_name in gas_names)}        minFullyContinuousAlpha.water 0.7;
        minPartlyContinuousAlpha.water 0.3;
    }}
}}

surfaceTension
{{
{''.join(surface_tension_sections)}}}

// ************************************************************************* //
""",
)


def make_model_block(phase_name: str, phase_index: int, section_type: str) -> str:
    if section_type == "virtualMass":
        if vm_model == "constantCoefficient":
            return f"""    {phase_name}_dispersedIn_water
    {{
        type            constantCoefficient;
        Cvm             {vm_coeff:g};
    }}
"""
        return optional_none_block(f"{phase_name}_dispersedIn_water")
    if section_type == "lift":
        if lift_model == "constantCoefficient":
            return f"""    {phase_name}_dispersedIn_water
    {{
        type            constantCoefficient;
        Cl              {lift_coeffs[phase_index]:g};
    }}
"""
        return optional_none_block(f"{phase_name}_dispersedIn_water")
    if section_type == "wallLubrication":
        if wall_model == "Antal":
            return f"""    {phase_name}_dispersedIn_water
    {{
        type            Antal;
        Cw1             {wall_cw1s[phase_index]:g};
        Cw2             {wall_cw2s[phase_index]:g};
    }}
"""
        return optional_none_block(f"{phase_name}_dispersedIn_water")
    if section_type == "turbulentDispersion":
        if td_model == "Burns":
            return f"""    {phase_name}_dispersedIn_water
    {{
        type            Burns;
        sigma           {td_sigmas[phase_index]:g};
    }}
"""
        return optional_none_block(f"{phase_name}_dispersedIn_water")
    raise RuntimeError(f"Unsupported section type {section_type}")


drag_sections = []
virtual_mass_sections = []
lift_sections = []
wall_sections = []
td_sections = []
for phase_index, phase_name in enumerate(gas_names):
    drag_sections.append(
        f"""    {phase_name}_dispersedIn_water
    {{
        type            {drag_model};
    }}
"""
    )
    drag_sections.append(
        f"""    water_dispersedIn_{phase_name}
    {{
        type            {drag_model};
    }}
"""
    )
    virtual_mass_sections.append(make_model_block(phase_name, phase_index, "virtualMass"))
    virtual_mass_sections.append(optional_none_block(f"water_dispersedIn_{phase_name}"))
    lift_sections.append(make_model_block(phase_name, phase_index, "lift"))
    lift_sections.append(optional_none_block(f"water_dispersedIn_{phase_name}"))
    wall_sections.append(make_model_block(phase_name, phase_index, "wallLubrication"))
    wall_sections.append(optional_none_block(f"water_dispersedIn_{phase_name}"))
    td_sections.append(make_model_block(phase_name, phase_index, "turbulentDispersion"))
    td_sections.append(optional_none_block(f"water_dispersedIn_{phase_name}"))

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
{''.join(drag_sections)}}}

virtualMass
{{
{''.join(virtual_mass_sections)}}}

lift
{{
{''.join(lift_sections)}}}

wallLubrication
{{
{''.join(wall_sections)}}}

turbulentDispersion
{{
{''.join(td_sections)}}}

// ************************************************************************* //
""",
)

heat_sections = []
for phase_name in gas_names:
    heat_sections.append(
        f"""{phase_name}_dispersedIn_water
{{
    type            RanzMarshall;
    residualAlpha   1e-4;
}}

water_dispersedIn_{phase_name}
{{
    type            RanzMarshall;
    residualAlpha   1e-4;
}}

"""
    )

heat_transfer = case_dir / "constant" / "heatTransfer"
write_text(
    heat_transfer,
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
    object      heatTransfer;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

blending
{{
    type            linear;
{''.join(f'    minPartlyContinuousAlpha.{phase_name} 0;\n    minFullyContinuousAlpha.{phase_name} 1;\n' for phase_name in gas_names)}    minPartlyContinuousAlpha.water 0;
    minFullyContinuousAlpha.water 1;
}}

{''.join(heat_sections)}// ************************************************************************* //
""",
)

block_mesh = case_dir / "system" / "blockMeshDict"
wall_faces = [
    "            (0 4 7 3)",
    "            (2 6 5 1)",
]
if is_quasi3d:
    wall_faces.extend(
        [
            "            (0 1 2 3)",
            "            (4 5 6 7)",
        ]
    )
write_text(
    block_mesh,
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
    type {( "empty" if not is_quasi3d else "patch" )};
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
{chr(10).join(wall_faces)}
        );
    }}
);

// ************************************************************************* //
""",
)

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
{''.join(f'    alpha.{phase_name}   0;\n' for phase_name in gas_names)}}}

zones
{{
    liquidColumn
    {{
        type        box;

        box         (0 0 -0.1) ({width} {height} 0.1);

        values
        {{
            alpha.water 1;
{''.join(f'            alpha.{phase_name}   0;\n' for phase_name in gas_names)}        }}
    }}
}}

// ************************************************************************* //
""",
)

ramp_times = [(0.0, 0.0)]
if startup_ramp > 0.0:
    ramp_times.append((startup_ramp, gas_velocity))
ramp_times.append((min(end_time, max(startup_ramp, 0.0) + max(startup_dt, 1.0e-3)), gas_velocity))
ramp_times.append((end_time, gas_velocity))
gas_velocity_value = vector_table(ramp_times)

if use_reduced_source_map:
    source_profile_block = f"""        type            codedFixedValue;
        value           uniform (0 0 0);
        name            reducedSourceProfile;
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

startFrom       startTime;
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

for phase_name, fraction in zip(gas_names, gas_fractions):
    inlet_alpha = 0.5 * fraction
    u_air = case_dir / "0" / f"U.{phase_name}"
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
    object      U.{phase_name};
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
        phi             phi.{phase_name};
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

    alpha_air_orig = case_dir / "0" / f"alpha.{phase_name}.orig"
    write_text(
        alpha_air_orig,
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
    object      alpha.{phase_name};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [];

internalField   uniform 0;

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform {inlet_alpha:g};
    }}
    outlet
    {{
        type            inletOutlet;
        phi             phi.{phase_name};
        inletValue      uniform 0;
        value           uniform 0;
    }}
    walls
    {{
        type            zeroGradient;
    }}
}}

// ************************************************************************* //
""",
    )
    shutil.copyfile(alpha_air_orig, case_dir / "0" / f"alpha.{phase_name}")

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

gas_holdup_functions = []
for phase_name in gas_names:
    gas_holdup_functions.append(
        f"""gasHoldup_{phase_name}
{{
    type            volFieldValue;
    libs            ("libfieldFunctionObjects.so");
    log             yes;
    writeFields     false;
    writeControl    runTime;
    writeInterval   {holdup_write_interval:g};
    cellZone        all;
    operation       volAverage;
    fields          (alpha.{phase_name});
}}
"""
    )

pressure_probe_locations = "\n".join(
    f"        ({x:g} {y:g} {z:g})"
    for _, (x, y, z) in probe_locations
)
gas_probe_locations = "\n".join(
    f"        ({x:g} {y:g} {z:g})"
    for _, (x, y, z) in gas_signal_locations
)
gas_probe_fields = " ".join(f"alpha.{phase_name}" for phase_name in gas_names)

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

{''.join(gas_holdup_functions)}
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
    fields          ({gas_probe_fields});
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
    {gas_probe_fields}
    U.water
);

// ************************************************************************* //
""",
)

metadata = {
    "phase_mode": phase_mode,
    "gas_phase_names": gas_names,
    "gas_class_diameters_m": gas_diameters,
    "gas_class_fractions": gas_fractions,
    "spanwise_mode": "quasi3d" if is_quasi3d else "quasi2d",
    "method_label": method_label,
    "startup_ramp_s": startup_ramp,
    "startup_delta_t_s": startup_dt,
    "production_delta_t_s": production_dt,
    "time_step_schedule": time_step_schedule,
    "field_write_interval_s": write_interval,
    "holdup_write_interval_s": holdup_write_interval,
    "dynamic_probe_interval_s": dynamic_probe_interval,
    "lift_coefficients": lift_coeffs,
    "td_sigmas": td_sigmas,
    "wall_cw1": wall_cw1s,
    "wall_cw2": wall_cw2s,
    "shape_aspect_ratio_proxy": shape_factors,
    "mobility_correction": mobility_correction,
    "mobility_reference_diameter_m": mobility_reference_diameter,
    "mobility_scaling_by_class": mobility_scales,
    "distributor_model": {
        "source_mode": distributor_source_mode,
        "effective_core_fraction": source_core_fraction,
        "edge_to_core_velocity_ratio": source_edge_ratio,
        "left_right_skew": source_skew,
        "source_nonuniformity_index": source_nonuniformity_index,
        "source_breakpoints_m": [left_break, right_break],
        "patch_velocity_profile_m_per_s": source_patch_velocities,
    },
    "pressure_probe_names": [name for name, _ in probe_locations],
    "pressure_probe_locations_m": [coords for _, coords in probe_locations],
    "gas_signal_probe_names": [name for name, _ in gas_signal_locations],
    "gas_signal_probe_locations_m": [coords for _, coords in gas_signal_locations],
}
(case_dir / "case_metadata.json").write_text(json.dumps(metadata, indent=2))
PY

(
    cd "${CASE_DIR}"
    echo "Running blockMesh for ${RUN_ID}"
    blockMesh > "${LOG_DIR}/blockMesh.log" 2>&1
    echo "Running setFields for ${RUN_ID}"
    setFields > "${LOG_DIR}/setFields.log" 2>&1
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
    "${UG_MPS}" "${HOLE_DIAMETER_M}" "${BUBBLE_DIAMETER_M}" \
    "${DRAG_MODEL}" "${LIFT_MODEL}" "${TD_MODEL}" "${VM_MODEL}" "${WALL_MODEL}" \
    "${AVG_START_S}" "${AVG_END_S}" "${STARTUP_DELTA_T_S}" "${DELTA_T_S}" "${END_TIME_S}" \
    "${WIDTH_M}" "${HEIGHT_M}" "${DEPTH_M}" "${CELLS_X}" "${CELLS_Y}" "${CELLS_Z}" \
    "${LOG_DIR}" "${PHASE_MODE}" "${STARTUP_RAMP_S}" "${GAS_CLASS_DIAMETERS_M}" "${GAS_CLASS_FRACTIONS}" \
    "${METHOD_LABEL}" "${TIME_STEP_SCHEDULE}" \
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
gas_names = metadata["gas_phase_names"]

history_sources = {
    phase_name: str((case_dir / "postProcessing" / f"gasHoldup_{phase_name}" / "0" / "volFieldValue.dat").relative_to(project_root))
    for phase_name in gas_names
}

payload = {
    "run_id": run_id,
    "case_name": case_kind,
    "case_dir": str(case_dir.relative_to(project_root)),
    "solver_path": "foamRun -solver multiphaseEuler",
    "superficial_gas_velocity_m_per_s": float(sys.argv[5]),
    "hole_diameter_m": float(sys.argv[6]),
    "bubble_diameter_m": float(sys.argv[7]),
    "drag_model": sys.argv[8],
    "lift_model": sys.argv[9],
    "turbulent_dispersion_model": sys.argv[10],
    "virtual_mass_model": sys.argv[11],
    "wall_lubrication_model": sys.argv[12],
    "averaging_window_s": [float(sys.argv[13]), float(sys.argv[14])],
    "startup_delta_t_s": float(sys.argv[15]),
    "delta_t_s": float(sys.argv[16]),
    "end_time_s": float(sys.argv[17]),
    "geometry_m": {
        "width": float(sys.argv[18]),
        "height": float(sys.argv[19]),
        "depth": float(sys.argv[20]),
    },
    "mesh_cells": [int(sys.argv[21]), int(sys.argv[22]), int(sys.argv[23])],
    "phase_mode": sys.argv[25],
    "startup_ramp_s": float(sys.argv[26]),
    "gas_class_diameters_input": sys.argv[27],
    "gas_class_fractions_input": sys.argv[28],
    "method_label": sys.argv[29],
    "time_step_schedule": sys.argv[30],
    "distributor_source_mode": sys.argv[31],
    "source_core_fraction": float(sys.argv[32]),
    "source_edge_ratio": float(sys.argv[33]),
    "source_skew": float(sys.argv[34]),
    "gas_phase_names": gas_names,
    "gas_class_diameters_m": metadata["gas_class_diameters_m"],
    "gas_class_fractions": metadata["gas_class_fractions"],
    "spanwise_mode": metadata["spanwise_mode"],
    "lift_coefficients": metadata["lift_coefficients"],
    "turbulent_dispersion_sigmas": metadata["td_sigmas"],
    "wall_cw1": metadata["wall_cw1"],
    "wall_cw2": metadata["wall_cw2"],
    "shape_aspect_ratio_proxy": metadata["shape_aspect_ratio_proxy"],
    "mobility_correction": metadata.get("mobility_correction", 0.0),
    "mobility_reference_diameter_m": metadata.get("mobility_reference_diameter_m"),
    "mobility_scaling_by_class": metadata.get("mobility_scaling_by_class", []),
    "distributor_model": metadata.get("distributor_model", {}),
    "history_sources": history_sources,
    "history_source": next(iter(history_sources.values())),
    "sample_base_dir": str((case_dir / "postProcessing" / "sample").relative_to(project_root)),
    "foam_log": str((Path(sys.argv[24]) / "foamRun.log").relative_to(project_root)),
    "pressure_probe_dir": str((case_dir / "postProcessing" / "pressureProbes").relative_to(project_root)),
    "pressure_probe_names": metadata["pressure_probe_names"],
    "pressure_probe_locations_m": metadata["pressure_probe_locations_m"],
    "gas_signal_probe_dir": str((case_dir / "postProcessing" / "gasSignalProbes").relative_to(project_root)),
    "gas_signal_probe_names": metadata["gas_signal_probe_names"],
    "gas_signal_probe_locations_m": metadata["gas_signal_probe_locations_m"],
    "dynamic_probe_interval_s": metadata["dynamic_probe_interval_s"],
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
