#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_csv_rows(path: Path) -> list[dict[str, float | str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def read_history(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            rows.append({"time": float(parts[0]), "value": float(parts[1])})
    return rows


def _numeric_dir_entries(parent: Path) -> list[tuple[float, Path]]:
    pairs: list[tuple[float, Path]] = []
    if not parent.exists():
        return pairs
    for child in parent.iterdir():
        if not child.is_dir():
            continue
        try:
            pairs.append((float(child.name), child))
        except ValueError:
            continue
    return sorted(pairs, key=lambda item: item[0])


def staged_file_sequence(path: Path, filename: str | None = None) -> list[Path]:
    if path.is_file():
        if path.parent.name.replace(".", "", 1).isdigit():
            siblings = [child / path.name for _, child in _numeric_dir_entries(path.parent.parent) if (child / path.name).exists()]
            if siblings:
                return siblings
        return [path]
    if path.is_dir():
        if filename and (path / filename).exists():
            return [path / filename]
        if path.name.replace(".", "", 1).isdigit() and filename:
            siblings = [child / filename for _, child in _numeric_dir_entries(path.parent) if (child / filename).exists()]
            if siblings:
                return siblings
        if filename:
            siblings = [child / filename for _, child in _numeric_dir_entries(path) if (child / filename).exists()]
            if siblings:
                return siblings
    return []


def combine_histories(history_sources: dict[str, str]) -> list[dict[str, float]]:
    combined: dict[float, float] = {}
    for history_path in history_sources.values():
        for resolved_path in staged_file_sequence(PROJECT_ROOT / history_path):
            for row in read_history(resolved_path):
                key = round(row["time"], 9)
                combined[key] = combined.get(key, 0.0) + row["value"]
    return [
        {"time": time_value, "liquid_bed_gas_holdup": combined[time_value]}
        for time_value in sorted(combined)
    ]


def write_history_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "liquid_bed_gas_holdup"])
        writer.writeheader()
        writer.writerows(rows)


def numeric_time_dirs(sample_base_dir: Path) -> list[tuple[float, Path]]:
    return _numeric_dir_entries(sample_base_dir)


def load_sample_table(path: Path) -> dict[str, np.ndarray]:
    header: list[str] | None = None
    rows: list[list[float]] = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            header = stripped.lstrip("#").split()
            continue
        rows.append([float(value) for value in stripped.split()])
    if not rows or not header:
        raise RuntimeError(f"Unable to parse sampled profile file {path}.")
    data = np.array(rows, dtype=float)
    if len(header) != data.shape[1]:
        raise RuntimeError(f"Header/data mismatch in sampled profile file {path}.")
    return {name: data[:, idx] for idx, name in enumerate(header)}


def probe_name_map(names: list[str]) -> dict[str, int]:
    return {name: index for index, name in enumerate(names)}


def read_probe_scalars(path: Path) -> tuple[np.ndarray, np.ndarray]:
    probe_count = 0
    rows: list[list[float]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            match = re.match(r"#\s*Probe\s+(\d+)", line)
            if match:
                probe_count = max(probe_count, int(match.group(1)) + 1)
            continue
        values = [float(token.strip("()")) for token in line.split()]
        rows.append(values)
    if not rows:
        return np.array([], dtype=float), np.zeros((0, 0), dtype=float)
    data = np.array(rows, dtype=float)
    times = data[:, 0]
    values = data[:, 1:]
    if probe_count and values.shape[1] != probe_count:
        raise RuntimeError(f"Probe count mismatch while reading {path}.")
    return times, values


def load_staged_probe_field(probe_dir: Path, filename: str) -> tuple[np.ndarray, np.ndarray]:
    paths = staged_file_sequence(probe_dir, filename=filename)
    if not paths:
        return np.array([], dtype=float), np.zeros((0, 0), dtype=float)
    combined: dict[float, np.ndarray] = {}
    width: int | None = None
    for path in paths:
        times, values = read_probe_scalars(path)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if width is None and values.size:
            width = values.shape[1]
        if values.size and width is not None and values.shape[1] != width:
            raise RuntimeError(f"Probe width mismatch while combining staged probe files for {path}.")
        for time_value, row in zip(times, values):
            combined[round(float(time_value), 9)] = row
    if not combined:
        return np.array([], dtype=float), np.zeros((0, width or 0), dtype=float)
    ordered_times = np.array(sorted(combined), dtype=float)
    ordered_values = np.vstack([combined[time_value] for time_value in ordered_times])
    return ordered_times, ordered_values


def load_pressure_probes(probe_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    return load_staged_probe_field(probe_dir, "p")


def load_total_gas_probes(probe_dir: Path, gas_phase_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    times_ref: np.ndarray | None = None
    total_values: np.ndarray | None = None
    for phase_name in gas_phase_names:
        times, values = load_staged_probe_field(probe_dir, f"alpha.{phase_name}")
        if times_ref is None:
            times_ref = times
            total_values = np.zeros_like(values)
        if values.shape != total_values.shape or not np.allclose(times, times_ref):
            raise RuntimeError("Gas-probe time series are not aligned across gas phases.")
        total_values += values
    if times_ref is None or total_values is None:
        return np.array([], dtype=float), np.zeros((0, 0), dtype=float)
    return times_ref, total_values


def block_ci(values: np.ndarray, max_blocks: int = 5) -> tuple[float, float]:
    if values.size == 0:
        return math.nan, math.nan
    if values.size == 1:
        return float(values.mean()), 0.0
    blocks = min(max_blocks, values.size)
    trimmed = values[: values.size - (values.size % blocks)] if values.size % blocks else values
    if trimmed.size == 0:
        trimmed = values
        blocks = values.size
    block_means = trimmed.reshape(blocks, -1).mean(axis=1)
    mean = float(block_means.mean())
    if block_means.size == 1:
        return mean, 0.0
    ci95 = 1.96 * float(block_means.std(ddof=1) / math.sqrt(block_means.size))
    return mean, ci95


def block_statistics(values: np.ndarray) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {}
    for blocks in (2, 3, 5):
        if values.size < blocks:
            continue
        mean, ci95 = block_ci(values, max_blocks=blocks)
        stats[f"{blocks}_blocks"] = {
            "block_count": blocks,
            "mean": mean,
            "ci95": ci95,
        }
    return stats


def moving_window_statistics(
    history_rows: list[dict[str, float]],
    avg_start: float,
    avg_end: float,
    window_length: float,
) -> list[dict[str, float]]:
    if window_length <= 0.0 or avg_end <= avg_start:
        return []
    starts = np.arange(avg_start, avg_end - window_length + 1.0e-9, window_length)
    windows: list[dict[str, float]] = []
    for start in starts:
        end = min(avg_end, start + window_length)
        values = np.array(
            [
                row["liquid_bed_gas_holdup"]
                for row in history_rows
                if start <= row["time"] <= end
            ],
            dtype=float,
        )
        if values.size == 0:
            continue
        mean, ci95 = block_ci(values)
        windows.append(
            {
                "start_s": float(start),
                "end_s": float(end),
                "mean": mean,
                "ci95": ci95,
                "sample_count": int(values.size),
            }
        )
    return windows


def stationarity_diagnostics(values: np.ndarray, times: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "first_half_mean": math.nan,
            "second_half_mean": math.nan,
            "absolute_drift": math.nan,
            "relative_drift": math.nan,
            "linear_slope_per_s": math.nan,
        }
    midpoint = values.size // 2
    first_half = values[: max(1, midpoint)]
    second_half = values[midpoint:] if midpoint else values
    first_mean = float(first_half.mean())
    second_mean = float(second_half.mean())
    absolute_drift = second_mean - first_mean
    relative_drift = absolute_drift / max(abs(float(values.mean())), 1.0e-12)
    slope = float(np.polyfit(times, values, 1)[0]) if values.size >= 2 else 0.0
    return {
        "first_half_mean": first_mean,
        "second_half_mean": second_mean,
        "absolute_drift": absolute_drift,
        "relative_drift": relative_drift,
        "linear_slope_per_s": slope,
    }


def profile_stats(samples: list[np.ndarray], ref_x: np.ndarray) -> dict[str, object]:
    interpolated = np.vstack([np.interp(ref_x, sample[:, 0], sample[:, 1]) for sample in samples])
    mean = interpolated.mean(axis=0)
    if interpolated.shape[0] == 1:
        ci95 = np.zeros_like(mean)
    else:
        ci95 = 1.96 * interpolated.std(axis=0, ddof=1) / math.sqrt(interpolated.shape[0])
    return {
        "x_m": ref_x.tolist(),
        "mean": mean.tolist(),
        "ci95": ci95.tolist(),
        "sample_count": int(interpolated.shape[0]),
    }


def integrated_profile_error(ref_x: np.ndarray, predicted: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    abs_diff = np.abs(predicted - reference)
    mae = float(abs_diff.mean())
    rmse = float(np.sqrt(np.mean((predicted - reference) ** 2)))
    denominator = float(np.trapezoid(np.abs(reference), ref_x))
    ipe = float(np.trapezoid(abs_diff, ref_x) / denominator) if denominator else math.nan
    return mae, rmse, ipe


def parse_log_metrics(path: Path) -> dict[str, float | int]:
    text = path.read_text() if path.exists() else ""
    courant_matches = [float(match) for match in re.findall(r"Courant Number mean:\s+[0-9.eE+-]+\s+max:\s+([0-9.eE+-]+)", text)]
    runtime_matches = [float(match) for match in re.findall(r"ExecutionTime =\s+([0-9.eE+-]+)", text)]
    warning_count = len(re.findall(r"FOAM Warning", text))
    benign_timeprecision_warnings = len(re.findall(r"Increas(?:ed|ing) the timePrecision", text))
    alpha_bounding_mentions = len(re.findall(r"bounding alpha|MULES", text, flags=re.IGNORECASE))
    out_of_bounds_mentions = len(re.findall(r"out of bounds", text, flags=re.IGNORECASE))
    phase_fraction_out_of_bounds = bool(re.search(r"phase fraction.*out of bounds|alpha.*out of bounds", text, flags=re.IGNORECASE))

    courant_by_time: list[tuple[float, float]] = []
    pending_courant: float | None = None
    for line in text.splitlines():
        co_match = re.search(r"Courant Number mean:\s+[0-9.eE+-]+\s+max:\s+([0-9.eE+-]+)", line)
        if co_match:
            pending_courant = float(co_match.group(1))
            continue
        time_match = re.search(r"Time =\s*([0-9.eE+-]+)s", line)
        if time_match and pending_courant is not None:
            courant_by_time.append((float(time_match.group(1)), pending_courant))
            pending_courant = None

    return {
        "max_courant": max(courant_matches) if courant_matches else math.nan,
        "final_execution_time_s": runtime_matches[-1] if runtime_matches else math.nan,
        "warning_count": max(0, warning_count - benign_timeprecision_warnings),
        "benign_timeprecision_warnings": benign_timeprecision_warnings,
        "alpha_bounding_mentions": alpha_bounding_mentions,
        "out_of_bounds_mentions": out_of_bounds_mentions,
        "phase_fraction_out_of_bounds": phase_fraction_out_of_bounds,
        "courant_by_time": courant_by_time,
    }


def compute_runtime_penalty(runtime_s: float) -> float:
    if math.isnan(runtime_s):
        return 1.0
    return min(1.0, runtime_s / 600.0)


def compute_courant_penalty(max_courant: float) -> float:
    if math.isnan(max_courant):
        return 1.0
    return min(2.0, max(0.0, max_courant - 0.5) / 5.0)


def startup_diagnostics(log_metrics: dict[str, float | int], startup_window_s: float) -> dict[str, float]:
    time_series = list(log_metrics["courant_by_time"])
    if not time_series:
        return {
            "startup_window_s": startup_window_s,
            "max_courant": math.nan,
            "mean_courant": math.nan,
            "relaxation_time_s": math.nan,
            "penalty": 1.0,
        }

    startup_values = [co for time, co in time_series if time <= startup_window_s]
    startup_max = max(startup_values) if startup_values else math.nan
    startup_mean = float(np.mean(startup_values)) if startup_values else math.nan

    relaxation_time = math.nan
    for index, (time, _) in enumerate(time_series):
        if max(co for _, co in time_series[index:]) <= 1.0:
            relaxation_time = time
            break

    penalty = 0.0
    if not math.isnan(startup_max):
        penalty += min(1.5, max(0.0, startup_max - 0.5) / 2.5)
    if not math.isnan(relaxation_time):
        penalty += min(1.0, relaxation_time / max(startup_window_s, 1.0))
    return {
        "startup_window_s": startup_window_s,
        "max_courant": startup_max,
        "mean_courant": startup_mean,
        "relaxation_time_s": relaxation_time,
        "penalty": penalty,
    }


def full_run_quality_diagnostics(
    log_metrics: dict[str, float | int],
    startup_window_s: float,
) -> dict[str, float | int]:
    time_series = list(log_metrics["courant_by_time"])
    if not time_series:
        return {
            "post_startup_max_courant": math.nan,
            "post_startup_mean_courant": math.nan,
            "spikes_above_1p0": 0,
            "spikes_above_2p0": 0,
            "spikes_above_5p0": 0,
        }

    production_values = [co for time, co in time_series if time > startup_window_s]
    if not production_values:
        production_values = [co for _, co in time_series]
    return {
        "post_startup_max_courant": float(max(production_values)),
        "post_startup_mean_courant": float(np.mean(production_values)),
        "spikes_above_1p0": int(sum(co > 1.0 for co in production_values)),
        "spikes_above_2p0": int(sum(co > 2.0 for co in production_values)),
        "spikes_above_5p0": int(sum(co > 5.0 for co in production_values)),
    }


def linear_trend(values: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    if values.size < 2 or times.size < 2:
        base = float(values[0]) if values.size else 0.0
        return 0.0, base
    slope, intercept = np.polyfit(times, values, 1)
    return float(slope), float(intercept)


def detrend_signal(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    if values.size < 2 or times.size < 2:
        return values - values.mean() if values.size else values
    slope, intercept = linear_trend(values, times)
    trend = slope * times + intercept
    return values - trend


def band_limited_signal(
    values: np.ndarray,
    times: np.ndarray,
    min_frequency_hz: float,
    max_frequency_hz: float,
) -> np.ndarray:
    if values.size < 8:
        return detrend_signal(values, times)
    dt = float(np.median(np.diff(times)))
    if dt <= 0.0:
        return detrend_signal(values, times)
    detrended = detrend_signal(values, times)
    spectrum = np.fft.rfft(detrended)
    freqs = np.fft.rfftfreq(detrended.size, d=dt)
    mask = (freqs >= min_frequency_hz) & (freqs <= max_frequency_hz)
    filtered = np.where(mask, spectrum, 0.0)
    return np.fft.irfft(filtered, n=detrended.size)


def dominant_frequency(
    values: np.ndarray,
    times: np.ndarray,
    min_frequency_hz: float = 0.0,
    max_frequency_hz: float | None = None,
) -> tuple[float, float, float]:
    if values.size < 8:
        return math.nan, math.nan, math.nan
    dt = float(np.median(np.diff(times)))
    if dt <= 0.0:
        return math.nan, math.nan, math.nan
    signal = values - values.mean()
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(signal.size, d=dt)
    if freqs.size <= 1:
        return math.nan, math.nan, math.nan
    power = np.abs(spectrum) ** 2
    power[0] = 0.0
    valid = freqs >= min_frequency_hz
    if max_frequency_hz is not None:
        valid &= freqs <= max_frequency_hz
    if not np.any(valid):
        return math.nan, math.nan, math.nan
    masked_power = np.where(valid, power, -1.0)
    peak_index = int(np.argmax(masked_power))
    total_power = float(np.sum(power))
    peak_fraction = float(power[peak_index] / total_power) if total_power > 0.0 else math.nan
    return float(freqs[peak_index]), float(power[peak_index]), peak_fraction


def skewness(values: np.ndarray) -> float:
    if values.size < 3:
        return math.nan
    centered = values - values.mean()
    std = centered.std(ddof=1)
    if std <= 0.0:
        return 0.0
    return float(np.mean((centered / std) ** 3))


def kurtosis(values: np.ndarray) -> float:
    if values.size < 4:
        return math.nan
    centered = values - values.mean()
    std = centered.std(ddof=1)
    if std <= 0.0:
        return 3.0
    return float(np.mean((centered / std) ** 4))


def autocorrelation_decay_time(values: np.ndarray, times: np.ndarray) -> float:
    if values.size < 8:
        return math.nan
    dt = float(np.median(np.diff(times)))
    signal = values - values.mean()
    if np.allclose(signal, 0.0):
        return 0.0
    corr = np.correlate(signal, signal, mode="full")[signal.size - 1 :]
    corr = corr / corr[0]
    for idx in range(1, corr.size):
        if corr[idx] <= math.e ** -1:
            return float(idx * dt)
    return float((corr.size - 1) * dt)


def signal_descriptor(
    values: np.ndarray,
    times: np.ndarray,
    hydrodynamic_band_hz: tuple[float, float] = (0.1, 2.0),
) -> dict[str, float]:
    centered = values - values.mean() if values.size else values
    detrended = detrend_signal(values, times) if values.size else values
    low_frequency = (
        band_limited_signal(values, times, hydrodynamic_band_hz[0], hydrodynamic_band_hz[1])
        if values.size
        else values
    )
    rms = float(np.sqrt(np.mean(centered ** 2))) if centered.size else math.nan
    detrended_rms = float(np.sqrt(np.mean(detrended ** 2))) if detrended.size else math.nan
    low_frequency_rms = float(np.sqrt(np.mean(low_frequency ** 2))) if low_frequency.size else math.nan
    slope, intercept = linear_trend(values, times) if values.size else (math.nan, math.nan)
    dom_freq, peak_power, peak_fraction = dominant_frequency(detrended, times)
    hydro_freq, hydro_power, hydro_peak_fraction = dominant_frequency(
        detrended,
        times,
        min_frequency_hz=hydrodynamic_band_hz[0],
        max_frequency_hz=hydrodynamic_band_hz[1],
    )
    return {
        "mean": float(values.mean()) if values.size else math.nan,
        "rms": rms,
        "detrended_rms": detrended_rms,
        "hydrodynamic_band_rms": low_frequency_rms,
        "linear_trend_slope_per_s": slope,
        "linear_trend_intercept": intercept,
        "end_to_end_drift": float(values[-1] - values[0]) if values.size >= 2 else math.nan,
        "dominant_frequency_hz": dom_freq,
        "psd_peak_power": peak_power,
        "psd_peak_fraction": peak_fraction,
        "hydrodynamic_dominant_frequency_hz": hydro_freq,
        "hydrodynamic_psd_peak_power": hydro_power,
        "hydrodynamic_psd_peak_fraction": hydro_peak_fraction,
        "skewness": skewness(values),
        "kurtosis": kurtosis(values),
        "autocorrelation_decay_s": autocorrelation_decay_time(values, times),
    }


def aligned_signal_correlation(
    first_values: np.ndarray,
    first_times: np.ndarray,
    second_values: np.ndarray,
    second_times: np.ndarray,
    max_lag_s: float = 1.0,
) -> float:
    if first_values.size < 4 or second_values.size < 4:
        return math.nan
    common_start = max(float(first_times.min()), float(second_times.min()))
    common_end = min(float(first_times.max()), float(second_times.max()))
    if common_end <= common_start:
        return math.nan
    base_times = first_times[(first_times >= common_start) & (first_times <= common_end)]
    if base_times.size < 4:
        return math.nan
    second_interp = np.interp(base_times, second_times, second_values)
    first_window = first_values[(first_times >= common_start) & (first_times <= common_end)]
    first_centered = first_window - np.mean(first_window)
    second_centered = second_interp - np.mean(second_interp)
    first_std = float(np.std(first_centered))
    second_std = float(np.std(second_centered))
    if first_std <= 0.0 or second_std <= 0.0:
        return math.nan
    base_dt = float(np.median(np.diff(base_times))) if base_times.size >= 2 else math.nan
    if math.isnan(base_dt) or base_dt <= 0.0:
        return float(np.corrcoef(first_centered, second_centered)[0, 1])
    max_lag_steps = max(0, int(round(max_lag_s / base_dt)))
    best = -1.0
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        if lag < 0:
            first_slice = first_centered[-lag:]
            second_slice = second_centered[: first_slice.size]
        elif lag > 0:
            first_slice = first_centered[:-lag]
            second_slice = second_centered[lag:]
        else:
            first_slice = first_centered
            second_slice = second_centered
        if first_slice.size < 4 or second_slice.size < 4:
            continue
        corr = abs(float(np.corrcoef(first_slice, second_slice)[0, 1]))
        best = max(best, corr)
    return best if best >= 0.0 else math.nan


def safe_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.array(values, dtype=float), ddof=1))


def profile_sigma_from_runs(sensitivity_runs: list[dict[str, object]], profile_key: str) -> dict[str, object]:
    available = [item for item in sensitivity_runs if profile_key in item.get("profiles", {})]
    if len(available) < 2:
        return {"available": False, "reference_x_m": [], "sigma": []}
    ref_x = np.array(available[0]["profiles"][profile_key]["reference_x_m"], dtype=float)
    profiles = np.vstack(
        [
            np.interp(
                ref_x,
                np.array(item["profiles"][profile_key]["reference_x_m"], dtype=float),
                np.array(item["profiles"][profile_key]["mean"], dtype=float),
            )
            for item in available
        ]
    )
    return {
        "available": True,
        "reference_x_m": ref_x.tolist(),
        "sigma": np.std(profiles, axis=0, ddof=1).tolist(),
    }


def load_numerical_sensitivity_envelope(project_root: Path) -> dict[str, object]:
    sensitivity_paths = sorted((project_root / "results" / "processed").glob("sens_*_analysis.json"))
    if len(sensitivity_paths) < 2:
        return {
            "available": False,
            "bulk_sigma": 0.0,
            "profile_sigma_by_key": {},
            "pressure_anchor_sigma": 0.0,
            "source_runs": [],
        }

    sensitivity_runs = [json.loads(path.read_text()) for path in sensitivity_paths]
    bulk_values = [float(item["bulk_holdup"]["mean"]) for item in sensitivity_runs]
    profile_keys = sorted(
        {
            key
            for item in sensitivity_runs
            for key in item.get("profiles", {}).keys()
            if key.startswith("gas_holdup_") or key.startswith("liquid_velocity_")
        }
    )
    pressure_anchor_values = [
        float(item.get("dynamic_observables", {}).get("anchor", {}).get("pressure_anchor_error", 0.0))
        for item in sensitivity_runs
        if isinstance(item.get("dynamic_observables", {}).get("anchor", {}).get("pressure_anchor_error"), (int, float))
    ]
    return {
        "available": True,
        "bulk_sigma": safe_std(bulk_values),
        "profile_sigma_by_key": {
            key: profile_sigma_from_runs(sensitivity_runs, key)
            for key in profile_keys
        },
        "pressure_anchor_sigma": safe_std(pressure_anchor_values),
        "source_runs": [item["run_id"] for item in sensitivity_runs],
    }


def load_benchmark_registry(reference_dir: Path) -> dict[str, object]:
    return json.loads((reference_dir / "benchmark_registry.json").read_text())


def load_profile_reference(reference_dir: Path, descriptor: dict[str, object]) -> dict[str, object]:
    rows = read_csv_rows(reference_dir / str(descriptor["reference_file"]))
    ref_x = np.array([float(row["x_m"]) for row in rows], dtype=float)
    ref_y = np.array([float(row[str(descriptor["reference_field"])]) for row in rows], dtype=float)
    uncertainty_field = descriptor.get("uncertainty_field")
    uncertainty = (
        np.array([float(row[str(uncertainty_field)]) for row in rows], dtype=float)
        if uncertainty_field
        else np.full_like(ref_y, math.nan, dtype=float)
    )
    return {
        **descriptor,
        "reference_x_m": ref_x,
        "reference_values": ref_y,
        "reference_uncertainty": uncertainty,
        "sample_section_name": descriptor.get("sample_section_name"),
    }


def numerical_profile_sigma(
    numerical_envelope: dict[str, object],
    profile_key: str,
    ref_x: np.ndarray,
) -> np.ndarray:
    if not numerical_envelope.get("available", False):
        return np.zeros_like(ref_x)
    sigma_payload = numerical_envelope.get("profile_sigma_by_key", {}).get(profile_key, {})
    if not sigma_payload or not sigma_payload.get("available", False):
        return np.zeros_like(ref_x)
    sigma_x = np.array(sigma_payload["reference_x_m"], dtype=float)
    sigma_y = np.array(sigma_payload["sigma"], dtype=float)
    return np.interp(ref_x, sigma_x, sigma_y)


def benchmark_mapping_audit(
    payload: dict[str, object],
    direct_profile_descriptors: list[dict[str, object]],
) -> dict[str, object]:
    geometry = payload.get("geometry_m", {})
    expected_geometry = {"width": 0.10, "height": 0.50, "depth": 0.05}
    geometry_errors = {
        key: abs(float(geometry.get(key, math.nan)) - value)
        for key, value in expected_geometry.items()
    }
    superficial_velocity_error = abs(float(payload.get("superficial_gas_velocity_m_per_s", math.nan)) - 0.002)
    distributor_error = abs(float(payload.get("hole_diameter_m", math.nan)) - 0.0002)
    averaging_window = payload.get("averaging_window_s", [math.nan, math.nan])
    averaging_duration = float(averaging_window[1]) - float(averaging_window[0]) if len(averaging_window) == 2 else math.nan
    valid = (
        all(error <= 1.0e-9 for error in geometry_errors.values())
        and superficial_velocity_error <= 1.0e-9
        and distributor_error <= 1.0e-9
        and averaging_duration >= 4.0
        and bool(direct_profile_descriptors)
    )
    return {
        "expected_geometry_m": expected_geometry,
        "geometry_errors_m": geometry_errors,
        "superficial_velocity_error_m_per_s": superficial_velocity_error,
        "distributor_hole_error_m": distributor_error,
        "averaging_window_s": averaging_window,
        "averaging_duration_s": averaging_duration,
        "primary_sample_planes_z_m": sorted(
            {
                float(item["plane_coordinate_m"])
                for item in direct_profile_descriptors
                if isinstance(item.get("plane_coordinate_m"), (int, float))
            }
        ),
        "valid": valid,
    }


def scoring_basis(
    payload: dict[str, object],
    avg_start: float,
    avg_end: float,
    pressure_window_times: np.ndarray,
    gas_window_times: np.ndarray,
    direct_profile_descriptors: list[dict[str, object]],
) -> dict[str, object]:
    exact_window = abs(avg_start - 10.0) <= 1.0e-9 and abs(avg_end - 15.0) <= 1.0e-9
    dynamic_anchor_available = bool(pressure_window_times.size) and bool(gas_window_times.size)
    benchmark_aligned = (
        abs(float(payload["geometry_m"]["width"]) - 0.10) <= 1.0e-9
        and abs(float(payload["geometry_m"]["height"]) - 0.50) <= 1.0e-9
        and abs(float(payload["geometry_m"]["depth"]) - 0.05) <= 1.0e-9
        and abs(float(payload["superficial_gas_velocity_m_per_s"]) - 0.002) <= 1.0e-9
        and abs(float(payload["hole_diameter_m"]) - 0.0002) <= 1.0e-9
    )
    direct_profiles_available = bool(direct_profile_descriptors)
    directly_comparable = benchmark_aligned and exact_window and direct_profiles_available
    return {
        "family": "retained_urcapa_ladder" if directly_comparable else "sensitivity_or_noncomparable_family",
        "basis_id": "urcapa_experimental_10_15" if directly_comparable else f"window_{avg_start:g}_{avg_end:g}_supplemental",
        "dynamic_anchor_available": dynamic_anchor_available,
        "benchmark_aligned": benchmark_aligned,
        "direct_profiles_available": direct_profiles_available,
        "exact_retained_window": exact_window,
        "directly_comparable_to_retained_ladder": directly_comparable,
        "ranking_basis": "experimental_local_profiles_only",
        "notes": (
            "Directly comparable to the retained ladder on the experimental local-profile basis."
            if directly_comparable
            else "Not directly comparable one-to-one with the retained ladder because the averaging window and/or benchmark mapping differs."
        ),
    }


def pressure_corruption_check(
    descriptor: dict[str, float],
    pressure_inferred_holdup: float,
    bulk_mean: float,
    column_height_m: float,
) -> dict[str, object]:
    hydrostatic_scale = 1000.0 * 9.81 * max(column_height_m, 1.0e-6)
    mean_pressure = abs(float(descriptor.get("mean", math.nan)))
    drift = abs(float(descriptor.get("end_to_end_drift", math.nan)))
    detrended_rms = abs(float(descriptor.get("detrended_rms", math.nan)))
    raw_rms = abs(float(descriptor.get("rms", math.nan)))
    common_mode_ratio = raw_rms / max(detrended_rms, 1.0e-9) if not math.isnan(raw_rms) else math.nan
    pressure_scale_ratio = mean_pressure / max(1.0e5 + hydrostatic_scale, 1.0)
    hydrostatic_drift_ratio = drift / max(hydrostatic_scale, 1.0)
    inferred_gap = (
        abs(pressure_inferred_holdup - bulk_mean) / max(abs(bulk_mean), abs(pressure_inferred_holdup), 1.0e-6)
        if not (math.isnan(pressure_inferred_holdup) or math.isnan(bulk_mean))
        else math.nan
    )
    reasons: list[str] = []
    if not math.isnan(pressure_scale_ratio) and pressure_scale_ratio > 2.5:
        reasons.append("pressure_reference_inconsistency")
    if not math.isnan(hydrostatic_drift_ratio) and hydrostatic_drift_ratio > 5.0:
        reasons.append("non_detrended_common_mode_drift")
    if not math.isnan(common_mode_ratio) and common_mode_ratio > 25.0:
        reasons.append("rms_dominated_by_trend")
    if not math.isnan(inferred_gap) and inferred_gap > 1.5 and pressure_scale_ratio > 2.5:
        reasons.append("pressure_anchor_physically_inconsistent")
    return {
        "valid": not reasons,
        "hydrostatic_scale_pa": hydrostatic_scale,
        "mean_pressure_scale_ratio": pressure_scale_ratio,
        "hydrostatic_drift_ratio": hydrostatic_drift_ratio,
        "raw_to_detrended_rms_ratio": common_mode_ratio,
        "reasons": reasons,
    }


def combined_sigma(components: list[float]) -> float:
    squares = [max(0.0, float(value)) ** 2 for value in components if not math.isnan(float(value))]
    if not squares:
        return 0.0
    return float(math.sqrt(sum(squares)))


def regime_indicators(d32_m: float, bulk_holdup: float, slip_velocity: float) -> dict[str, float | bool]:
    rho_l = 1000.0
    rho_g = 1.2
    sigma = 0.07
    gravity = 9.81
    eo = gravity * (rho_l - rho_g) * d32_m**2 / sigma
    we = rho_l * slip_velocity**2 * d32_m / sigma
    return {
        "eotvos_number": eo,
        "weber_number": we,
        "representative_slip_velocity_m_per_s": slip_velocity,
        "bulk_void_fraction": bulk_holdup,
        "monodisperse_structural_limit": bool(bulk_holdup > 0.0 and d32_m > 0.0 and bulk_holdup < 0.05 and eo > 1.0),
    }


def d32_from_weights(weights: dict[str, float], diameters: dict[str, float]) -> float:
    numerator = 0.0
    denominator = 0.0
    for phase_name, alpha_value in weights.items():
        diameter = diameters[phase_name]
        numerator += alpha_value * diameter**3
        denominator += alpha_value * diameter**2
    if denominator <= 0.0:
        return float(np.mean(list(diameters.values())))
    return numerator / denominator


def aspect_ratio_proxy(diameter: float) -> float:
    gravity = 9.81
    rho_l = 1000.0
    rho_g = 1.2
    sigma = 0.07
    eo = max(0.0, gravity * (rho_l - rho_g) * diameter**2 / sigma)
    return 1.0 + 0.163 * eo**0.757


def shape_correction_factor(diameter: float) -> float:
    return float(np.clip(aspect_ratio_proxy(diameter) ** (1.0 / 3.0), 1.0, 1.8))


def compute_mass_transfer(
    payload: dict[str, object],
    bulk_holdup: float,
    section_phase_means: dict[str, dict[str, float]],
    liquid_profiles: dict[str, np.ndarray],
) -> dict[str, object]:
    diffusivity = 2.0e-9
    nu = 1.0e-6
    gas_diameters = dict(zip(payload["gas_phase_names"], payload["gas_class_diameters_m"]))

    def slip_velocity(alpha_value: float, mean_liquid_velocity: float) -> float:
        gas_rise = float(payload["superficial_gas_velocity_m_per_s"]) / max(alpha_value, 1.0e-6)
        return max(1.0e-4, gas_rise - mean_liquid_velocity)

    section_outputs: dict[str, object] = {}
    kla_values_higbie = []
    kla_values_froessling = []
    sectional_screening_kla_values = []
    axial_dispersion_reference = []
    liquid_velocity_reference = []
    for section_name, phase_weights in section_phase_means.items():
        section_alpha = float(sum(phase_weights.values()))
        d32 = d32_from_weights(phase_weights, gas_diameters)
        shape_factor = shape_correction_factor(d32)
        aspect_ratio = aspect_ratio_proxy(d32)
        liquid_mean = float(np.mean(liquid_profiles.get(section_name, np.array([0.0]))))
        slip = slip_velocity(section_alpha, liquid_mean)
        gas_velocity = float(payload["superficial_gas_velocity_m_per_s"]) / max(section_alpha, 1.0e-6)
        reynolds = slip * d32 / nu
        schmidt = nu / diffusivity
        a_i = shape_factor * 6.0 * section_alpha / max(d32, 1.0e-9)
        k_l_higbie = 2.0 * math.sqrt(diffusivity * slip / (math.pi * max(d32, 1.0e-9)))
        sherwood = 2.0 + 0.552 * math.sqrt(max(reynolds, 0.0)) * (schmidt ** (1.0 / 3.0))
        k_l_froessling = shape_factor * sherwood * diffusivity / max(d32, 1.0e-9)
        kla_higbie = k_l_higbie * a_i
        kla_froessling = k_l_froessling * a_i
        axial_dispersion = max(1.0e-6, 0.12 * float(payload["geometry_m"]["height"]) * slip)
        liquid_axial_dispersion = max(1.0e-6, (1.0 - section_alpha) * axial_dispersion)
        gas_axial_dispersion = max(1.0e-7, section_alpha * axial_dispersion)
        kla_values_higbie.append(kla_higbie)
        kla_values_froessling.append(kla_froessling)
        sectional_screening_kla = 0.5 * (kla_higbie + kla_froessling)
        sectional_screening_kla_values.append(sectional_screening_kla)
        axial_dispersion_reference.append(axial_dispersion)
        liquid_velocity_reference.append(abs(liquid_mean))
        section_outputs[section_name] = {
            "gas_holdup": section_alpha,
            "phase_holdup_breakdown": phase_weights,
            "d32_m": d32,
            "aspect_ratio_proxy": aspect_ratio,
            "shape_correction_factor": shape_factor,
            "slip_velocity_m_per_s": slip,
            "axial_dispersion_m2_per_s": axial_dispersion,
            "liquid_axial_dispersion_m2_per_s": liquid_axial_dispersion,
            "gas_axial_dispersion_m2_per_s": gas_axial_dispersion,
            "gas_velocity_m_per_s": gas_velocity,
            "liquid_velocity_m_per_s": liquid_mean,
            "interfacial_area_m2_per_m3": a_i,
            "kLa_higbie_s_inv": kla_higbie,
            "kLa_froessling_s_inv": kla_froessling,
            "screening_mean_kLa_s_inv": sectional_screening_kla,
        }

    mean_slip = float(np.mean([item["slip_velocity_m_per_s"] for item in section_outputs.values()])) if section_outputs else 0.0
    mean_axial_dispersion = float(np.mean(axial_dispersion_reference)) if axial_dispersion_reference else 1.0e-6
    axial_peclet = mean_slip * float(payload["geometry_m"]["height"]) / max(mean_axial_dispersion, 1.0e-9)
    dispersion_correction = axial_peclet / (1.0 + axial_peclet) if axial_peclet > 0.0 else 0.0
    mean_higbie = float(np.mean(kla_values_higbie)) if kla_values_higbie else math.nan
    mean_froessling = float(np.mean(kla_values_froessling)) if kla_values_froessling else math.nan
    mean_screening_kla = (
        float(np.mean(sectional_screening_kla_values))
        if sectional_screening_kla_values
        else math.nan
    )
    mean_liquid_velocity = max(float(np.mean(liquid_velocity_reference)) if liquid_velocity_reference else 0.0, 1.0e-4)
    mean_gas_velocity = max(float(np.mean([item["gas_velocity_m_per_s"] for item in section_outputs.values()])) if section_outputs else 0.0, 1.0e-4)
    mean_liquid_dispersion = max(float(np.mean([item["liquid_axial_dispersion_m2_per_s"] for item in section_outputs.values()])) if section_outputs else 0.0, 1.0e-6)
    mean_gas_dispersion = max(float(np.mean([item["gas_axial_dispersion_m2_per_s"] for item in section_outputs.values()])) if section_outputs else 0.0, 1.0e-7)
    liquid_axial_peclet = mean_liquid_velocity * float(payload["geometry_m"]["height"]) / max(mean_liquid_dispersion, 1.0e-9)
    gas_axial_peclet = mean_gas_velocity * float(payload["geometry_m"]["height"]) / max(mean_gas_dispersion, 1.0e-9)
    liquid_dispersion_factor = liquid_axial_peclet / (1.0 + liquid_axial_peclet) if liquid_axial_peclet > 0.0 else 0.0
    gas_dispersion_factor = gas_axial_peclet / (1.0 + gas_axial_peclet) if gas_axial_peclet > 0.0 else 0.0
    two_phase_coupling_factor = math.sqrt(max(gas_dispersion_factor * liquid_dispersion_factor, 0.0))
    liquid_contact_time = float(payload["geometry_m"]["height"]) / mean_liquid_velocity
    gas_contact_time = float(payload["geometry_m"]["height"]) / mean_gas_velocity
    liquid_uptake_fraction = 1.0 - math.exp(-max(mean_screening_kla, 0.0) * liquid_contact_time * liquid_dispersion_factor)
    gas_depletion_fraction = 1.0 - math.exp(-max(mean_screening_kla, 0.0) * gas_contact_time * gas_dispersion_factor)
    two_phase_effective_kla = max(mean_screening_kla, 0.0) * two_phase_coupling_factor
    return {
        "surrogate_type": "two_phase_axial_dispersion_emulator_conditioned_on_retained_hydrodynamics",
        "averaging_rule": (
            "Each section reports arithmetic mean kLa = 0.5*(kLa_higbie + kLa_froessling). "
            "The global screening mean is the arithmetic mean of those sectional screening values over the sampled sections. "
            "The two-phase effective kLa then applies the gas-liquid axial-dispersion coupling factor to that same global screening mean."
        ),
        "limitations": [
            "The calculation is a postprocessed surrogate rather than a coupled species-transport simulation.",
            "Bubble shape is represented through an Eotvos-based aspect-ratio proxy rather than resolved interface deformation.",
            "The two-phase axial-dispersion treatment is emulated from sectional hydrodynamics rather than solved inside the CFD transport equations.",
            "The emulator is dimensionless and screening-oriented; it estimates relative gas depletion and liquid uptake trends, not a benchmarked dissolved-species concentration field.",
        ],
        "bulk_reference_holdup": bulk_holdup,
        "section_outputs": section_outputs,
        "two_phase_axial_dispersion_emulator": {
            "liquid_axial_peclet_number": liquid_axial_peclet,
            "gas_axial_peclet_number": gas_axial_peclet,
            "liquid_dispersion_factor": liquid_dispersion_factor,
            "gas_dispersion_factor": gas_dispersion_factor,
            "two_phase_coupling_factor": two_phase_coupling_factor,
            "liquid_contact_time_s": liquid_contact_time,
            "gas_contact_time_s": gas_contact_time,
            "liquid_uptake_fraction": liquid_uptake_fraction,
            "gas_depletion_fraction": gas_depletion_fraction,
            "two_phase_effective_kLa_s_inv": two_phase_effective_kla,
        },
        "global_screening_values": {
            "higbie_mean_kLa_s_inv": mean_higbie,
            "froessling_mean_kLa_s_inv": mean_froessling,
            "screening_mean_kLa_s_inv": mean_screening_kla,
            "axial_peclet_number": axial_peclet,
            "dispersion_correction_factor": dispersion_correction,
            "dispersion_corrected_higbie_kLa_s_inv": mean_higbie * dispersion_correction if kla_values_higbie else math.nan,
            "dispersion_corrected_froessling_kLa_s_inv": mean_froessling * dispersion_correction if kla_values_froessling else math.nan,
            "two_phase_effective_kLa_s_inv": two_phase_effective_kla,
            "liquid_uptake_fraction": liquid_uptake_fraction,
            "gas_depletion_fraction": gas_depletion_fraction,
        },
    }


def structural_risk_penalty(mesh_cells: list[int]) -> float:
    spanwise_cells = max(int(mesh_cells[2]), 1)
    return min(0.20, 0.20 / spanwise_cells)


def admissibility_gate(
    payload: dict[str, object],
    log_metrics: dict[str, float | int],
    startup: dict[str, float],
    stationarity: dict[str, float],
    benchmark_mapping: dict[str, object],
    pressure_health: dict[str, object],
    history_sample_count: int,
    profile_sample_count: int,
    key_metrics: list[float],
) -> dict[str, object]:
    reasons: list[str] = []
    if int(log_metrics["warning_count"]) > 0 or int(log_metrics["out_of_bounds_mentions"]) > 0:
        reasons.append("boundedness_or_solver_warning")
    if float(startup["max_courant"]) > 0.75 or float(startup["penalty"]) > 1.0:
        reasons.append("startup_cleanliness_failure")
    if float(log_metrics["max_courant"]) > 8.0 or bool(log_metrics["phase_fraction_out_of_bounds"]):
        reasons.append("full_run_numerical_stress")
    if history_sample_count < 2:
        reasons.append("partial_history_window")
    if profile_sample_count < 2:
        reasons.append("partial_profile_window")
    if any(not math.isfinite(float(value)) for value in key_metrics):
        reasons.append("analysis_nan")
    if abs(float(stationarity["relative_drift"])) > 0.05:
        reasons.append("stationarity_failure")
    if not bool(benchmark_mapping["valid"]):
        reasons.append("benchmark_mapping_failure")
    if not bool(pressure_health["valid"]):
        reasons.append("pressure_signal_corruption")
    return {
        "admissible": not reasons,
        "failure_reasons": reasons,
        "numerically_stressed": float(log_metrics["max_courant"]) > 5.0 or abs(float(stationarity["relative_drift"])) > 0.02,
        "pressure_usable": bool(pressure_health["valid"]),
    }


def window_sufficiency_summary(
    avg_start: float,
    avg_end: float,
    history_sample_count: int,
    profile_sample_count: int,
    pressure_sample_count: int,
    gas_probe_sample_count: int,
) -> dict[str, object]:
    bulk_target = 10
    profile_target = 5
    dynamic_target = 20
    return {
        "window_start_s": avg_start,
        "window_end_s": avg_end,
        "window_duration_s": avg_end - avg_start,
        "bulk_holdup_samples": history_sample_count,
        "profile_snapshots": profile_sample_count,
        "pressure_samples": pressure_sample_count,
        "gas_signal_samples": gas_probe_sample_count,
        "targets": {
            "bulk_holdup_samples": bulk_target,
            "profile_snapshots": profile_target,
            "dynamic_signal_samples": dynamic_target,
        },
        "bulk_holdup_sufficient": history_sample_count >= bulk_target,
        "profile_snapshots_sufficient": profile_sample_count >= profile_target,
        "dynamic_signals_sufficient": pressure_sample_count >= dynamic_target and gas_probe_sample_count >= dynamic_target,
        "sufficient_for_ranked_direct_comparison": (
            history_sample_count >= bulk_target
            and profile_sample_count >= profile_target
            and pressure_sample_count >= dynamic_target
            and gas_probe_sample_count >= dynamic_target
        ),
    }


def aggregate_profile_group(
    profiles: dict[str, dict[str, object]],
    keys: list[str],
    metric_name: str,
) -> float:
    values = [
        float(profiles[key][metric_name])
        for key in keys
        if key in profiles and isinstance(profiles[key].get(metric_name), (int, float))
    ]
    return float(np.mean(values)) if values else math.nan


def aggregate_profile_coverage(
    profiles: dict[str, dict[str, object]],
    keys: list[str],
) -> float:
    values = [
        float(profiles[key]["coverage_fraction"])
        for key in keys
        if key in profiles and isinstance(profiles[key].get("coverage_fraction"), (int, float))
    ]
    return float(np.mean(values)) if values else math.nan


def response_vector(
    bulk_mean: float,
    gas_ref_x: np.ndarray,
    gas_mean: np.ndarray,
    vel_ref_x: np.ndarray,
    vel_mean: np.ndarray,
    stationarity: dict[str, float],
    runtime_penalty: float,
    courant_penalty: float,
    boundedness_penalty: float,
    startup_penalty: float,
    dynamic_anchor: dict[str, float],
) -> dict[str, float]:
    gas_center = float(np.interp(0.05, gas_ref_x, gas_mean))
    gas_wall_mean = 0.5 * (
        float(np.interp(gas_ref_x.min(), gas_ref_x, gas_mean))
        + float(np.interp(gas_ref_x.max(), gas_ref_x, gas_mean))
    )
    plume_peakedness = gas_center - gas_wall_mean
    upward_core_velocity = float(np.max(vel_mean))
    downward_wall_velocity = float(np.min(vel_mean))
    circulation_intensity = max(abs(upward_core_velocity), abs(downward_wall_velocity))
    liquid_profile_skew = float(np.trapezoid(vel_mean, vel_ref_x))
    return {
        "bed_gas_holdup": bulk_mean,
        "gas_plume_peakedness": plume_peakedness,
        "upward_core_velocity_m_per_s": upward_core_velocity,
        "downward_wall_velocity_m_per_s": downward_wall_velocity,
        "circulation_intensity_m_per_s": circulation_intensity,
        "liquid_profile_integral_m2_per_s": liquid_profile_skew,
        "stationarity_relative_drift": float(stationarity["relative_drift"]),
        "pressure_anchor_error": float(dynamic_anchor["pressure_anchor_error"]),
        "frequency_consistency_error": float(dynamic_anchor["frequency_consistency_error"]),
        "pressure_plume_correlation_penalty": float(dynamic_anchor["pressure_plume_correlation_penalty"]),
        "pressure_symmetry_error": float(dynamic_anchor["pressure_symmetry_error"]),
        "startup_penalty": startup_penalty,
        "runtime_penalty": runtime_penalty,
        "courant_penalty": courant_penalty,
        "boundedness_penalty": boundedness_penalty,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--avg-start", type=float)
    parser.add_argument("--avg-end", type=float)
    parser.add_argument("--window-length", type=float, default=5.0)
    parser.add_argument("--analysis-tag")
    args = parser.parse_args()

    payload = json.loads(Path(args.prediction).read_text())
    payload.setdefault("gas_phase_names", ["air"])
    payload.setdefault("gas_class_diameters_m", [float(payload.get("bubble_diameter_m", 0.003))])
    payload.setdefault("gas_class_fractions", [1.0])
    payload.setdefault("spanwise_mode", "quasi3d" if int(payload.get("mesh_cells", [0, 0, 1])[2]) > 1 else "quasi2d")
    payload.setdefault("method_label", payload["run_id"])
    payload.setdefault("lift_coefficients", [])
    payload.setdefault("turbulent_dispersion_sigmas", [])
    payload.setdefault("wall_cw1", [])
    payload.setdefault("wall_cw2", [])
    payload.setdefault("shape_aspect_ratio_proxy", [])
    if "history_sources" not in payload and "history_source" in payload:
        payload["history_sources"] = {"air": payload["history_source"]}
    reference_dir = Path(args.reference_dir)
    output_path = Path(args.output)
    metrics_path = Path(args.metrics)

    history_rows = combine_histories(payload["history_sources"])
    history_csv = output_path.with_name(f"{payload['run_id']}_holdup_history.csv")
    write_history_csv(history_csv, history_rows)

    avg_start = args.avg_start if args.avg_start is not None else float(payload["averaging_window_s"][0])
    avg_end = args.avg_end if args.avg_end is not None else float(payload["averaging_window_s"][1])
    history_window = [
        row for row in history_rows if avg_start <= row["time"] <= avg_end
    ]
    history_values = np.array([row["liquid_bed_gas_holdup"] for row in history_window], dtype=float)
    history_times = np.array([row["time"] for row in history_window], dtype=float)
    if history_values.size == 0:
        raise RuntimeError(f"No holdup-history samples found in averaging window {avg_start}:{avg_end}.")
    bulk_mean, bulk_ci95 = block_ci(history_values)
    moving_windows = moving_window_statistics(history_rows, avg_start, avg_end, args.window_length)
    stationarity = stationarity_diagnostics(history_values, history_times)

    benchmark_registry = load_benchmark_registry(reference_dir)
    sommer_provenance = json.loads((reference_dir / "sommer_2023_reference_provenance.json").read_text())
    ganguli_provenance = json.loads((reference_dir / "ganguli_2026_reference_provenance.json").read_text())
    dynamic_anchor_provenance = json.loads((reference_dir / "dynamic_anchor_provenance.json").read_text())
    numerical_envelope = load_numerical_sensitivity_envelope(PROJECT_ROOT)

    bulk_ref_row = read_csv_rows(reference_dir / "ganguli_2026_bulk_holdup_reference.csv")[0]
    bulk_ref = float(bulk_ref_row["liquid_bed_gas_holdup"])
    bulk_abs_error = abs(bulk_mean - bulk_ref)
    bulk_rel_error = bulk_abs_error / bulk_ref if bulk_ref else math.nan

    sample_base_dir = PROJECT_ROOT / payload["sample_base_dir"]
    sample_dirs = [
        (time_value, directory)
        for time_value, directory in numeric_time_dirs(sample_base_dir)
        if avg_start <= time_value <= avg_end
    ]
    if not sample_dirs:
        raise RuntimeError(f"No sample directories found in averaging window {avg_start}:{avg_end}.")

    primary_direct_profiles = [
        load_profile_reference(reference_dir, item)
        for item in benchmark_registry["primary_direct_experimental_profiles"]
    ]
    comparator_profiles = [
        load_profile_reference(reference_dir, item)
        for item in benchmark_registry["literature_cfd_comparators"]
    ]

    direct_samples_by_key: dict[str, list[np.ndarray]] = {
        str(item["profile_key"]): [] for item in primary_direct_profiles
    }
    gas_profiles_by_section: dict[str, list[np.ndarray]] = {}
    liquid_profiles_by_section: dict[str, list[np.ndarray]] = {}
    phase_means_by_section: dict[str, dict[str, list[float]]] = {}
    for _, directory in sample_dirs:
        for section_name in ("crossSection_y0p10", "crossSection_y0p25", "crossSection_y0p40"):
            sample = load_sample_table(directory / f"{section_name}.xy")
            x = sample["x"]
            gas_columns = [column for column in sample if column.startswith("alpha.")]
            gas_total = np.sum(np.vstack([sample[column] for column in gas_columns]), axis=0)
            liquid_velocity = sample["U.water_y"]
            gas_profiles_by_section.setdefault(section_name, []).append(np.column_stack([x, gas_total]))
            liquid_profiles_by_section.setdefault(section_name, []).append(liquid_velocity)
            section_phase_means = phase_means_by_section.setdefault(section_name, {})
            for phase_name in payload["gas_phase_names"]:
                section_phase_means.setdefault(phase_name, []).append(float(np.mean(sample[f"alpha.{phase_name}"])))
            for descriptor in primary_direct_profiles:
                if section_name != descriptor.get("sample_section_name"):
                    continue
                profile_key = str(descriptor["profile_key"])
                if str(descriptor["observable_group"]).startswith("gas_holdup"):
                    direct_samples_by_key[profile_key].append(np.column_stack([x, gas_total]))
                else:
                    direct_samples_by_key[profile_key].append(np.column_stack([x, liquid_velocity]))

    profiles: dict[str, dict[str, object]] = {}
    profile_sample_count = math.inf
    primary_gas_keys: list[str] = []
    primary_velocity_keys: list[str] = []
    for descriptor in primary_direct_profiles:
        profile_key = str(descriptor["profile_key"])
        profile_samples = direct_samples_by_key.get(profile_key, [])
        if not profile_samples:
            raise RuntimeError(f"Missing sampled profile data for {profile_key}.")
        ref_x = np.array(descriptor["reference_x_m"], dtype=float)
        ref_y = np.array(descriptor["reference_values"], dtype=float)
        profile_stats_payload = profile_stats(profile_samples, ref_x)
        profile_mean = np.array(profile_stats_payload["mean"], dtype=float)
        mae, rmse, ipe = integrated_profile_error(ref_x, profile_mean, ref_y)
        ci = np.array(profile_stats_payload["ci95"], dtype=float)
        ref_uncertainty = np.array(descriptor["reference_uncertainty"], dtype=float)
        stationarity_sigma = np.maximum(np.abs(profile_mean) * abs(float(stationarity["relative_drift"])), ref_uncertainty)
        numerical_sigma = numerical_profile_sigma(numerical_envelope, profile_key, ref_x)
        total_sigma = np.sqrt(ref_uncertainty**2 + ci**2 + stationarity_sigma**2 + numerical_sigma**2)
        uncertainty_scaled_error = float(np.mean(np.abs(profile_mean - ref_y) / np.maximum(total_sigma, 1.0e-9)))
        coverage_fraction = float(np.mean(np.abs(profile_mean - ref_y) <= total_sigma))
        profiles[profile_key] = {
            "reference_x_m": ref_x.tolist(),
            "reference": ref_y.tolist(),
            **profile_stats_payload,
            "MAE": mae,
            "RMSE": rmse,
            "integrated_profile_error": ipe,
            "uncertainty_total": total_sigma.tolist(),
            "uncertainty_scaled_error": uncertainty_scaled_error,
            "digitization_sigma": ref_uncertainty.tolist(),
            "coverage_fraction": coverage_fraction,
            "benchmark_classification": descriptor["classification"],
            "benchmark_reference_label": descriptor["reference_label"],
            "plane_coordinate_m": descriptor["plane_coordinate_m"],
            "plane_label": descriptor["plane_label"],
            "observable_group": descriptor["observable_group"],
            "reference_source": str(descriptor["reference_file"]),
        }
        profile_sample_count = min(profile_sample_count, int(profile_stats_payload["sample_count"]))
        if descriptor["observable_group"] == "gas_holdup_profile":
            primary_gas_keys.append(profile_key)
        else:
            primary_velocity_keys.append(profile_key)

    comparator_profile_outputs: dict[str, dict[str, object]] = {}
    for descriptor in comparator_profiles:
        section_name = "crossSection_y0p25"
        if descriptor["observable_group"] == "gas_holdup_profile":
            comparator_samples = gas_profiles_by_section.get(section_name, [])
        else:
            comparator_samples = [
                np.column_stack([gas_profiles_by_section[section_name][idx][:, 0], liquid_profiles_by_section[section_name][idx]])
                for idx in range(len(liquid_profiles_by_section.get(section_name, [])))
            ]
        if not comparator_samples:
            continue
        ref_x = np.array(descriptor["reference_x_m"], dtype=float)
        ref_y = np.array(descriptor["reference_values"], dtype=float)
        comparator_stats = profile_stats(comparator_samples, ref_x)
        comparator_mean = np.array(comparator_stats["mean"], dtype=float)
        mae, rmse, ipe = integrated_profile_error(ref_x, comparator_mean, ref_y)
        comparator_profile_outputs[str(descriptor["profile_key"])] = {
            "reference_x_m": ref_x.tolist(),
            "reference": ref_y.tolist(),
            **comparator_stats,
            "MAE": mae,
            "RMSE": rmse,
            "integrated_profile_error": ipe,
            "benchmark_classification": descriptor["classification"],
            "benchmark_reference_label": descriptor["reference_label"],
            "plane_coordinate_m": descriptor["plane_coordinate_m"],
            "plane_label": descriptor["plane_label"],
            "reference_source": str(descriptor["reference_file"]),
        }

    profile_sample_count = int(profile_sample_count) if math.isfinite(profile_sample_count) else 0
    primary_gas_ipe = aggregate_profile_group(profiles, primary_gas_keys, "integrated_profile_error")
    primary_velocity_ipe = aggregate_profile_group(profiles, primary_velocity_keys, "integrated_profile_error")
    primary_gas_uncertainty_scaled_error = aggregate_profile_group(profiles, primary_gas_keys, "uncertainty_scaled_error")
    primary_velocity_uncertainty_scaled_error = aggregate_profile_group(profiles, primary_velocity_keys, "uncertainty_scaled_error")
    primary_gas_coverage = aggregate_profile_coverage(profiles, primary_gas_keys)
    primary_velocity_coverage = aggregate_profile_coverage(profiles, primary_velocity_keys)
    response_gas_key = primary_gas_keys[0]
    response_velocity_key = primary_velocity_keys[0]
    gas_ref_x = np.array(profiles[response_gas_key]["reference_x_m"], dtype=float)
    gas_mean = np.array(profiles[response_gas_key]["mean"], dtype=float)
    vel_ref_x = np.array(profiles[response_velocity_key]["reference_x_m"], dtype=float)
    vel_mean = np.array(profiles[response_velocity_key]["mean"], dtype=float)

    log_metrics = parse_log_metrics(PROJECT_ROOT / payload["foam_log"])
    runtime_penalty = compute_runtime_penalty(float(log_metrics["final_execution_time_s"]))
    courant_penalty = compute_courant_penalty(float(log_metrics["max_courant"]))
    boundedness_penalty = min(
        0.20,
        0.05 * int(log_metrics["warning_count"]) + 0.02 * int(log_metrics["out_of_bounds_mentions"] > 0),
    )
    startup = startup_diagnostics(log_metrics, startup_window_s=max(2.0, float(payload.get("startup_ramp_s", 0.0)) + 1.0))
    full_run_quality = full_run_quality_diagnostics(
        log_metrics,
        startup_window_s=float(startup["startup_window_s"]),
    )

    if "pressure_probe_dir" in payload and "pressure_probe_names" in payload:
        pressure_times, pressure_values = load_pressure_probes(PROJECT_ROOT / payload["pressure_probe_dir"])
        pressure_indices = probe_name_map(payload["pressure_probe_names"])
    else:
        pressure_times = np.array([], dtype=float)
        pressure_values = np.zeros((0, 0), dtype=float)
        pressure_indices = {}
    if "gas_signal_probe_dir" in payload and "gas_signal_probe_names" in payload:
        gas_probe_times, gas_probe_values = load_total_gas_probes(
            PROJECT_ROOT / payload["gas_signal_probe_dir"],
            payload["gas_phase_names"],
        )
        gas_indices = probe_name_map(payload["gas_signal_probe_names"])
    else:
        gas_probe_times = np.array([], dtype=float)
        gas_probe_values = np.zeros((0, 0), dtype=float)
        gas_indices = {}

    pressure_mask = (pressure_times >= avg_start) & (pressure_times <= avg_end)
    gas_probe_mask = (gas_probe_times >= avg_start) & (gas_probe_times <= avg_end)
    pressure_window_times = pressure_times[pressure_mask]
    pressure_window = pressure_values[pressure_mask, :] if pressure_values.size else np.zeros((0, 0))
    gas_window_times = gas_probe_times[gas_probe_mask]
    gas_window = gas_probe_values[gas_probe_mask, :] if gas_probe_values.size else np.zeros((0, 0))

    left_mid_p = pressure_window[:, pressure_indices["left_mid"]] if pressure_window.size and "left_mid" in pressure_indices else np.array([], dtype=float)
    right_mid_p = pressure_window[:, pressure_indices["right_mid"]] if pressure_window.size and "right_mid" in pressure_indices else np.array([], dtype=float)
    left_low_p = pressure_window[:, pressure_indices["left_low"]] if pressure_window.size and "left_low" in pressure_indices else np.array([], dtype=float)
    left_high_p = pressure_window[:, pressure_indices["left_high"]] if pressure_window.size and "left_high" in pressure_indices else np.array([], dtype=float)
    right_low_p = pressure_window[:, pressure_indices["right_low"]] if pressure_window.size and "right_low" in pressure_indices else np.array([], dtype=float)
    right_high_p = pressure_window[:, pressure_indices["right_high"]] if pressure_window.size and "right_high" in pressure_indices else np.array([], dtype=float)

    pressure_mid_mean = 0.5 * (left_mid_p + right_mid_p) if left_mid_p.size else np.array([], dtype=float)
    pressure_mid_diff = left_mid_p - right_mid_p if left_mid_p.size else np.array([], dtype=float)
    pressure_left_desc = signal_descriptor(left_mid_p, pressure_window_times)
    pressure_right_desc = signal_descriptor(right_mid_p, pressure_window_times)
    pressure_mean_desc = signal_descriptor(pressure_mid_mean, pressure_window_times)
    pressure_diff_desc = signal_descriptor(pressure_mid_diff, pressure_window_times)

    left_low_high_dp = left_low_p - left_high_p if left_low_p.size else np.array([], dtype=float)
    right_low_high_dp = right_low_p - right_high_p if right_low_p.size else np.array([], dtype=float)
    dp_mean = float(np.mean(np.concatenate([left_low_high_dp, right_low_high_dp]))) if left_low_high_dp.size else math.nan
    rho_l = 1000.0
    gravity = 9.81
    delta_z = 0.30
    pressure_inferred_holdup = 1.0 - dp_mean / (rho_l * gravity * delta_z) if not math.isnan(dp_mean) else math.nan
    pressure_inferred_holdup = float(np.clip(pressure_inferred_holdup, -0.25, 0.95)) if not math.isnan(pressure_inferred_holdup) else math.nan

    gas_left = gas_window[:, gas_indices["gas_left"]] if gas_window.size and "gas_left" in gas_indices else np.array([], dtype=float)
    gas_center = gas_window[:, gas_indices["gas_center"]] if gas_window.size and "gas_center" in gas_indices else np.array([], dtype=float)
    gas_right = gas_window[:, gas_indices["gas_right"]] if gas_window.size and "gas_right" in gas_indices else np.array([], dtype=float)
    plume_signal = gas_center - 0.5 * (gas_left + gas_right) if gas_center.size else np.array([], dtype=float)
    pressure_mid_hydrodynamic = band_limited_signal(pressure_mid_mean, pressure_window_times, 0.1, 2.0) if pressure_mid_mean.size else np.array([], dtype=float)
    plume_hydrodynamic = band_limited_signal(plume_signal, gas_window_times, 0.1, 2.0) if plume_signal.size else np.array([], dtype=float)
    plume_desc = signal_descriptor(plume_signal, gas_window_times)
    pressure_plume_correlation = aligned_signal_correlation(
        pressure_mid_hydrodynamic,
        pressure_window_times,
        plume_hydrodynamic,
        gas_window_times,
    )
    pressure_plume_correlation_penalty = (
        1.0 - abs(pressure_plume_correlation)
        if not math.isnan(pressure_plume_correlation)
        else 1.0
    )

    pressure_anchor_error = (
        min(
            2.0,
            abs(pressure_inferred_holdup - bulk_mean)
            / max(abs(pressure_inferred_holdup), abs(bulk_mean), 1.0e-6),
        )
        if not math.isnan(pressure_inferred_holdup)
        else 1.0
    )
    frequency_consistency_error = (
        abs(
            pressure_mean_desc["hydrodynamic_dominant_frequency_hz"]
            - plume_desc["hydrodynamic_dominant_frequency_hz"]
        )
        / max(
            max(
                abs(pressure_mean_desc["hydrodynamic_dominant_frequency_hz"]),
                abs(plume_desc["hydrodynamic_dominant_frequency_hz"]),
            ),
            0.1,
        )
        if not (
            math.isnan(pressure_mean_desc["hydrodynamic_dominant_frequency_hz"])
            or math.isnan(plume_desc["hydrodynamic_dominant_frequency_hz"])
        )
        else 1.0
    )
    pressure_symmetry_error = (
        abs(pressure_left_desc["hydrodynamic_band_rms"] - pressure_right_desc["hydrodynamic_band_rms"])
        / max(0.5 * (pressure_left_desc["hydrodynamic_band_rms"] + pressure_right_desc["hydrodynamic_band_rms"]), 1.0e-9)
        if not (
            math.isnan(pressure_left_desc["hydrodynamic_band_rms"])
            or math.isnan(pressure_right_desc["hydrodynamic_band_rms"])
        )
        else 1.0
    )
    stationarity_penalty = min(1.0, abs(float(stationarity["relative_drift"])))

    benchmark_mapping = benchmark_mapping_audit(payload, primary_direct_profiles)
    score_basis = scoring_basis(
        payload=payload,
        avg_start=avg_start,
        avg_end=avg_end,
        pressure_window_times=pressure_window_times,
        gas_window_times=gas_window_times,
        direct_profile_descriptors=primary_direct_profiles,
    )
    pressure_health = pressure_corruption_check(
        descriptor=pressure_mean_desc,
        pressure_inferred_holdup=pressure_inferred_holdup,
        bulk_mean=bulk_mean,
        column_height_m=float(payload["geometry_m"]["height"]),
    )
    gate = admissibility_gate(
        payload=payload,
        log_metrics=log_metrics,
        startup=startup,
        stationarity=stationarity,
        benchmark_mapping=benchmark_mapping,
        pressure_health=pressure_health,
        history_sample_count=int(history_values.size),
        profile_sample_count=profile_sample_count,
        key_metrics=[bulk_mean, bulk_rel_error, primary_gas_ipe, primary_velocity_ipe],
    )
    window_sufficiency = window_sufficiency_summary(
        avg_start=avg_start,
        avg_end=avg_end,
        history_sample_count=int(history_values.size),
        profile_sample_count=profile_sample_count,
        pressure_sample_count=int(pressure_window_times.size),
        gas_probe_sample_count=int(gas_window_times.size),
    )

    bulk_benchmark_sigma = max(0.15 * bulk_ref, 2.5e-4)
    bulk_stationarity_sigma = abs(float(stationarity["absolute_drift"]))
    bulk_numerical_sigma = float(numerical_envelope["bulk_sigma"]) if numerical_envelope["available"] else 0.0
    bulk_total_sigma = combined_sigma(
        [
            bulk_benchmark_sigma,
            bulk_ci95,
            bulk_stationarity_sigma,
            bulk_numerical_sigma,
        ]
    )
    bulk_uncertainty_scaled_error = bulk_abs_error / max(bulk_total_sigma, 1.0e-9)
    bulk_within_band = bulk_abs_error <= bulk_total_sigma

    pressure_anchor_sigma = combined_sigma(
        [
            0.10,
            abs(float(stationarity["relative_drift"])),
            float(numerical_envelope["pressure_anchor_sigma"]) if numerical_envelope["available"] else 0.0,
        ]
    )
    pressure_uncertainty_scaled_error = (
        pressure_anchor_error / max(pressure_anchor_sigma, 1.0e-9)
        if gate["pressure_usable"]
        else math.nan
    )

    legacy_objective = (
        0.35 * bulk_rel_error
        + 0.30 * primary_gas_ipe
        + 0.25 * primary_velocity_ipe
        + 0.05 * courant_penalty
        + 0.05 * runtime_penalty
        + boundedness_penalty
    )

    reduced_phase_means = {
        section_name: {
            phase_name: float(np.mean(values))
            for phase_name, values in section_means.items()
        }
        for section_name, section_means in phase_means_by_section.items()
    }
    liquid_profiles_mean = {
        key: np.mean(np.vstack(value), axis=0) for key, value in liquid_profiles_by_section.items()
    }
    mass_transfer = compute_mass_transfer(
        payload=payload,
        bulk_holdup=bulk_mean,
        section_phase_means=reduced_phase_means,
        liquid_profiles=liquid_profiles_mean,
    )

    retained_sections = list(mass_transfer["section_outputs"].values())
    representative_d32 = float(np.mean([section["d32_m"] for section in retained_sections])) if retained_sections else float(payload["gas_class_diameters_m"][0])
    representative_slip = float(np.mean([section["slip_velocity_m_per_s"] for section in retained_sections])) if retained_sections else 0.0
    regime = regime_indicators(representative_d32, bulk_mean, representative_slip)
    regime_penalty = (
        0.08
        if payload.get("phase_mode") == "monodisperse"
        and bulk_rel_error > 1.5
        and bool(regime["monodisperse_structural_limit"])
        else 0.0
    )
    structure_penalty = structural_risk_penalty(payload["mesh_cells"])

    dynamic_anchor = {
        "pressure_inferred_holdup": pressure_inferred_holdup,
        "pressure_anchor_error": pressure_anchor_error,
        "pressure_uncertainty_scaled_error": pressure_uncertainty_scaled_error,
        "frequency_consistency_error": frequency_consistency_error,
        "pressure_plume_correlation": pressure_plume_correlation,
        "pressure_plume_correlation_penalty": pressure_plume_correlation_penalty,
        "pressure_symmetry_error": pressure_symmetry_error,
        "pressure_signal_health": pressure_health,
    }

    raw_direct_profile_objective = 0.45 * primary_gas_ipe + 0.55 * primary_velocity_ipe
    uncertainty_residual_contribution = (
        0.10 * primary_gas_uncertainty_scaled_error
        + 0.10 * primary_velocity_uncertainty_scaled_error
    )
    direct_profile_objective = raw_direct_profile_objective + uncertainty_residual_contribution
    quality_penalty = (
        0.03 * stationarity_penalty
        + 0.03 * float(startup["penalty"])
        + 0.02 * courant_penalty
        + 0.02 * runtime_penalty
        + boundedness_penalty
    )
    raw_pressure_secondary_contribution = (
        0.12 * float(pressure_uncertainty_scaled_error)
        + 0.08 * frequency_consistency_error
        + 0.06 * pressure_plume_correlation_penalty
        + 0.02 * pressure_symmetry_error
        if gate["pressure_usable"] and not math.isnan(pressure_uncertainty_scaled_error)
        else 0.0
    )
    bulk_secondary_raw = 0.10 * bulk_uncertainty_scaled_error
    bulk_secondary_cap = 0.10 * direct_profile_objective
    bulk_secondary_contribution = min(bulk_secondary_raw, bulk_secondary_cap)
    dynamic_anchor["bulk_correlation_secondary_contribution_raw"] = bulk_secondary_raw
    dynamic_anchor["bulk_correlation_secondary_contribution_cap"] = bulk_secondary_cap
    dynamic_anchor["bulk_correlation_secondary_contribution_applied"] = bulk_secondary_contribution
    # Pressure remains a secondary hydrodynamic anchor and may not dominate the
    # experimental direct-profile objective.
    pressure_secondary_cap = 0.10 * direct_profile_objective if gate["pressure_usable"] else 0.0
    pressure_secondary_contribution = min(raw_pressure_secondary_contribution, pressure_secondary_cap)
    dynamic_anchor["pressure_secondary_contribution_raw"] = raw_pressure_secondary_contribution
    dynamic_anchor["pressure_secondary_contribution_cap"] = pressure_secondary_cap
    dynamic_anchor["pressure_secondary_contribution_applied"] = pressure_secondary_contribution
    conditioning_contribution = structure_penalty + regime_penalty
    dynamic_objective = (
        direct_profile_objective
        + bulk_secondary_contribution
        + pressure_secondary_contribution
        + quality_penalty
        + conditioning_contribution
    )
    final_ranking_score = dynamic_objective if gate["admissible"] else 1.0e6
    posterior_predictive_checks = {
        "bulk_holdup": {
            "within_uncertainty_band": bulk_within_band,
            "normalized_residual": bulk_abs_error / max(bulk_total_sigma, 1.0e-9),
            "classification": "correlation",
        },
        "gas_holdup_profile": {
            "pointwise_coverage_fraction": primary_gas_coverage,
            "mean_normalized_residual": primary_gas_uncertainty_scaled_error,
            "within_screening_band": primary_gas_coverage >= 0.50,
            "classification": "experimental benchmark",
        },
        "liquid_velocity_profile": {
            "pointwise_coverage_fraction": primary_velocity_coverage,
            "mean_normalized_residual": primary_velocity_uncertainty_scaled_error,
            "within_screening_band": primary_velocity_coverage >= 0.50,
            "classification": "experimental benchmark",
        },
        "direct_observables_all_pass": primary_gas_coverage >= 0.50 and primary_velocity_coverage >= 0.50,
    }
    ablation = {
        "raw_observables_only": raw_direct_profile_objective,
        "plus_uncertainty_scaling": uncertainty_residual_contribution,
        "plus_bulk_secondary_layer": bulk_secondary_contribution,
        "plus_pressure_secondary_layer": pressure_secondary_contribution,
        "plus_quality_penalties": quality_penalty,
        "plus_conditioning": conditioning_contribution,
        "hard_gate_applied": 0.0 if gate["admissible"] else 1.0e6,
        "final_score": final_ranking_score,
    }

    analysis = {
        **payload,
        "analysis_tag": args.analysis_tag or "default",
        "averaging_window_s": [avg_start, avg_end],
        "history_csv": (
            str(history_csv.relative_to(PROJECT_ROOT))
            if history_csv.is_absolute() and PROJECT_ROOT in history_csv.parents
            else str(history_csv)
        ),
        "bulk_holdup": {
            "observable": "liquid_bed_gas_holdup",
            "benchmark_classification": "correlation",
            "benchmark_reference_label": "Ganguli et al. (2026) Eq. 24 low-Ug correlation",
            "reference_source": "ganguli_2026_bulk_holdup_reference.csv",
            "reference_value": bulk_ref,
            "mean": bulk_mean,
            "ci95": bulk_ci95,
            "MAE": bulk_abs_error,
            "RMSE": bulk_abs_error,
            "relative_error": bulk_rel_error,
            "uncertainty_total": bulk_total_sigma,
            "uncertainty_scaled_error": bulk_uncertainty_scaled_error,
            "uncertainty_components": {
                "benchmark": bulk_benchmark_sigma,
                "block_ci95": bulk_ci95,
                "stationarity": bulk_stationarity_sigma,
                "numerical_sensitivity": bulk_numerical_sigma,
            },
        },
        "profiles": profiles,
        "comparator_profiles": comparator_profile_outputs,
        "benchmark_provenance": {
            "primary_experimental_benchmark": sommer_provenance,
            "literature_cfd_comparator": ganguli_provenance,
            "secondary_dynamic_anchor": dynamic_anchor_provenance,
            "registry": benchmark_registry,
        },
        "quality": {
            "max_courant": log_metrics["max_courant"],
            "final_execution_time_s": log_metrics["final_execution_time_s"],
            "warning_count": log_metrics["warning_count"],
            "alpha_bounding_mentions": log_metrics["alpha_bounding_mentions"],
            "out_of_bounds_mentions": log_metrics["out_of_bounds_mentions"],
            "phase_fraction_out_of_bounds": log_metrics["phase_fraction_out_of_bounds"],
            "runtime_penalty": runtime_penalty,
            "courant_penalty": courant_penalty,
            "boundedness_penalty": boundedness_penalty,
            "startup": startup,
            "full_run": full_run_quality,
        },
        # Retain compatibility with older downstream readers while exposing the
        # richer nested quality block above.
        "startup_metrics": startup,
        "full_run_metrics": full_run_quality,
        "runtime": log_metrics["final_execution_time_s"],
        "warnings_count": log_metrics["warning_count"],
        "stationarity": stationarity,
        "time_window_samples": {
            "bulk_holdup_samples": int(history_values.size),
            "profile_snapshots": profile_sample_count,
            "pressure_samples": int(pressure_window_times.size),
            "gas_signal_samples": int(gas_window_times.size),
        },
        "window_sufficiency": window_sufficiency,
        "decision_logic": {
            "G_adm": gate["admissible"],
            "S_suff": window_sufficiency["sufficient_for_ranked_direct_comparison"],
            "D_cmp": score_basis["directly_comparable_to_retained_ladder"],
            "G_adm_label": "admissibility gate",
            "S_suff_label": "sample sufficiency for ranked comparison",
            "D_cmp_label": "direct-comparability flag",
        },
        "pressure_signal": pressure_health,
        "statistical_convergence": {
            "window_length_s": args.window_length,
            "sample_count": int(history_values.size),
            "block_statistics": block_statistics(history_values),
            "moving_windows": moving_windows,
            "stationarity": stationarity,
        },
        "benchmark_mapping": benchmark_mapping,
        "score_basis": score_basis,
        "feasibility_gate": gate,
        "uncertainty_model": {
            "bulk_reference_sigma": bulk_benchmark_sigma,
            "numerical_sensitivity_envelope": numerical_envelope,
            "pressure_anchor_sigma": pressure_anchor_sigma,
        },
        "dynamic_observables": {
            "pressure_mid_left": pressure_left_desc,
            "pressure_mid_right": pressure_right_desc,
            "pressure_mid_mean": pressure_mean_desc,
            "pressure_mid_difference": pressure_diff_desc,
            "plume_signal_midline": plume_desc,
            "anchor": dynamic_anchor,
        },
        "regime_conditioning": {
            **regime,
            "regime_penalty": regime_penalty,
            "structural_risk_penalty": structure_penalty,
        },
        "response_weights": {
            "urcapa": {
                "direct_gas_profile_uncertainty_scaled_error": 0.45,
                "direct_liquid_velocity_uncertainty_scaled_error": 0.55,
                "bulk_correlation_secondary_uncertainty_scaled_error": 0.10,
                "pressure_secondary_uncertainty_scaled_error": 0.12,
                "frequency_consistency_error": 0.08,
                "pressure_plume_correlation_penalty": 0.06,
                "pressure_symmetry_error": 0.02,
                "bulk_secondary_cap_fraction_of_direct_profile_objective": 0.10,
                "pressure_secondary_cap_fraction_of_direct_profile_objective": 0.10,
                "stationarity_penalty": 0.03,
                "startup_penalty": 0.03,
                "courant_penalty": 0.02,
                "runtime_penalty": 0.02,
            },
            "conditioning": {
                "structural_risk_penalty": structure_penalty,
                "regime_penalty": regime_penalty,
                "boundedness_penalty": boundedness_penalty,
            },
            "pressure_mode": "secondary_low_frequency_anchor_only",
        },
        "response_vector": response_vector(
            bulk_mean=bulk_mean,
            gas_ref_x=gas_ref_x,
            gas_mean=gas_mean,
            vel_ref_x=vel_ref_x,
            vel_mean=vel_mean,
            stationarity=stationarity,
            runtime_penalty=runtime_penalty,
            courant_penalty=courant_penalty,
            boundedness_penalty=boundedness_penalty,
            startup_penalty=float(startup["penalty"]),
            dynamic_anchor=dynamic_anchor,
        ),
        "ablation": ablation,
        "primary_direct_metrics": {
            "gas_profile_integrated_error": primary_gas_ipe,
            "liquid_velocity_integrated_error": primary_velocity_ipe,
            "gas_profile_uncertainty_scaled_error": primary_gas_uncertainty_scaled_error,
            "liquid_velocity_uncertainty_scaled_error": primary_velocity_uncertainty_scaled_error,
            "gas_profile_coverage_fraction": primary_gas_coverage,
            "liquid_velocity_coverage_fraction": primary_velocity_coverage,
            "raw_direct_profile_objective": raw_direct_profile_objective,
            "uncertainty_residual_contribution": uncertainty_residual_contribution,
            "direct_profile_objective": direct_profile_objective,
        },
        "legacy_static_response_score": legacy_objective,
        "novel_response_score": dynamic_objective,
        "urcapa_score": dynamic_objective,
        "final_ranking_score": final_ranking_score,
        "posterior_predictive_checks": posterior_predictive_checks,
        "mass_transfer": mass_transfer,
    }
    output_path.write_text(json.dumps(analysis, indent=2))

    metrics = {
        "run_id": payload["run_id"],
        "analysis_tag": args.analysis_tag or "default",
        "averaging_window_s": [avg_start, avg_end],
        "observable_set": "experimental_local_profiles_plus_capped_secondary_anchors",
        "bulk_holdup_relative_error": bulk_rel_error,
        "bulk_uncertainty_scaled_error": bulk_uncertainty_scaled_error,
        "gas_profile_integrated_error": primary_gas_ipe,
        "gas_profile_uncertainty_scaled_error": primary_gas_uncertainty_scaled_error,
        "liquid_velocity_integrated_error": primary_velocity_ipe,
        "liquid_velocity_uncertainty_scaled_error": primary_velocity_uncertainty_scaled_error,
        "gas_profile_coverage_fraction": primary_gas_coverage,
        "liquid_velocity_coverage_fraction": primary_velocity_coverage,
        "direct_profile_objective": direct_profile_objective,
        "bulk_secondary_contribution_raw": bulk_secondary_raw,
        "bulk_secondary_contribution_cap": bulk_secondary_cap,
        "bulk_secondary_contribution_applied": bulk_secondary_contribution,
        "pressure_anchor_error": pressure_anchor_error,
        "pressure_uncertainty_scaled_error": pressure_uncertainty_scaled_error,
        "frequency_consistency_error": frequency_consistency_error,
        "pressure_plume_correlation_penalty": pressure_plume_correlation_penalty,
        "pressure_secondary_contribution_raw": raw_pressure_secondary_contribution,
        "pressure_secondary_contribution_cap": pressure_secondary_cap,
        "pressure_secondary_contribution_applied": pressure_secondary_contribution,
        "startup_penalty": float(startup["penalty"]),
        "courant_penalty": courant_penalty,
        "runtime_penalty": runtime_penalty,
        "boundedness_penalty": boundedness_penalty,
        "stationarity_relative_drift": stationarity["relative_drift"],
        "legacy_static_response_score": legacy_objective,
        "novel_response_score": dynamic_objective,
        "urcapa_score": dynamic_objective,
        "final_ranking_score": final_ranking_score,
        "admissible": gate["admissible"],
        "G_adm": gate["admissible"],
        "S_suff": window_sufficiency["sufficient_for_ranked_direct_comparison"],
        "D_cmp": score_basis["directly_comparable_to_retained_ladder"],
        "directly_comparable_to_retained_ladder": score_basis["directly_comparable_to_retained_ladder"],
        "score_basis_id": score_basis["basis_id"],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
