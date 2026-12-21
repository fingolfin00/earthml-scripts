import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

from selection import configure_matplotlib, get_selection

configure_matplotlib()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr
from earthml import (
    ClimPeriod,
    FieldName,
    LeadtimeUnit,
    Settings,
    get_and_subset_datasets,
    get_normalized_dataset,
    get_normalized_fields,
    select_leadtimes,
    select_time_range,
)
from earthml.metrics import (
    ImprovementUnit,
    build_metric_improvements,
    get_metrics,
    get_required_improvement_metrics,
    is_deterministic,
)
from earthml.plots import plot_spatial_map, safe_label
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from metrics import resolve_spatial_range
from spectra import (
    aggregate_spectra_by_time,
    fourier_scale_components,
    high_frequency_rms,
    radial_power_spectrum_dataarray,
    spearman_vs_wavenumber,
    summarize_spectra,
)
from tqdm.auto import tqdm

# ==========================================================
# Data selection
# ==========================================================

PLOT_SPLIT: Literal["train", "val", "test"] = "test"
LEADTIMES: list[int] | None = None
# LEADTIMES = [72]

NORMALIZED_SOURCE: Literal["saved", "reconstructed", "auto"] = "reconstructed"
ALLOW_NORMALIZER_REFIT = False
INTERPOLATE_ANALYSIS: bool | None = None
BUILD_ANALYSIS = True
NEURAL_MEMBER: int | None = None

# None -> all samples. Otherwise, a zero-based sample position.
SAMPLE_WITHIN_INIT: int | None = None

# Channel positions, selected independently in input and target space.
# None includes ALL channels, including input encoding channels if present.
INPUT_CHANNELS: list[int] | None = [0]
TARGET_CHANNELS: list[int] | None = None

# Selected-time plots only. Full-split spectra and performance are always
# calculated over the selected split, not just these timestamps.
WANTED_TIMES: list[str] | None = None
# WANTED_TIMES = ["2025-03-08T00:00:00", "2025-02-02T00:00:00"]

LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None
# LAT_RANGE = (30, 45)
# LON_RANGE = (-108, -90)

# ==========================================================
# Spectral fields
# ==========================================================

# All derived fields use the selected baseline in normalized target space
SPECTRAL_BASELINE: Literal[
    "baseline", "baseline_climatological", "baseline_zero_correction"
] = "baseline"

SPECTRAL_FIELDS: tuple[FieldName, ...] = (
    "input",
    # "baseline",
    "target",
    "corrected",
    "input_error",
    "corrected_error",
    "ideal_correction",
    "correction",
)

FIELD_LABELS = {
    "input": "NN input",
    "baseline": "Reference baseline",
    "target": "NN target",
    "corrected": "NN prediction",
    "input_error": "Baseline error",
    "corrected_error": "Corrected error",
    "ideal_correction": "Ideal correction",
    "correction": "Applied correction",
    "input_squared_error": "Baseline squared error",
    "corrected_squared_error": "Corrected squared error",
    "squared_error_improvement": "Squared error change",
}

# ==========================================================
# Radial spectra
# ==========================================================

SPECTRAL_N_BINS = 30
SPECTRAL_BATCH_SIZE = 32  # Number of initialization fields read together
HIGH_FREQ_THRESHOLD = 0.5
REMOVE_SPATIAL_MEAN = True
APPLY_HANN_WINDOW = True
NORMALIZE_POWER = True

# The sample CSV always preserves individual samples. The by-time CSV always
# averages their spectra (after FFT), never their spatial fields.

# ==========================================================
# Physical performance
# ==========================================================

# Performance is evaluated on the physical ensemble means of FC and MLFC,
# relative to the original FC, independently of SPECTRAL_BASELINE.
# Every sample of the same initialization shares this physical score
COMPUTE_PERFORMANCE = True
PERFORMANCE_METRIC = "rmse"
PERFORMANCE_IMPROVEMENT_UNIT: ImprovementUnit = "Δ"
N_BEST_TIMESTEPS = 4
N_WORST_TIMESTEPS = 4

# ==========================================================
# Plot settings
# ==========================================================

PLOT_SELECTED_TIMES = False
PLOT_BEST_WORST_SPECTRA = False
PLOT_SPEARMAN_VS_WAVENUMBER = False
PLOT_ALL_TIMES_MEDIAN = True
PLOT_POWER_LOG_SCALE = True
PLOT_FIGSIZE = (8, 5)
DPI = 250
REGENERATE_PLOTS = True

# ==========================================================
# Fourier-filtered maps
# ==========================================================

PLOT_SELECTED_FILTERED_FIELDS = False
FILTER_FIELDS: tuple[FieldName, ...] = ("input",)
PLOT_ORIGINAL_FIELDS = False
PLOT_LOWPASS_FIELDS = True
PLOT_HIGHPASS_FIELDS = True
PLOT_HIGHFREQ_RMS_FIELDS = False
HIGHFREQ_RMS_SIGMA = 2.0

# Shared scale across all selected times/samples of a field and channel
FILTER_FIELD_QUANTILE = 0.99
FILTER_PLOT_TYPE: Literal["pcolormesh", "contourf"] = "pcolormesh"
FILTER_PLOT_CMAP = "RdBu_r"
FILTER_RMS_CMAP = "viridis"
FILTER_PLOT_LEVELS = 21
FILTER_PLOT_FIGSIZE = (12, 8)

# ==========================================================
# Validation and data selection
# ==========================================================

def validate_configuration() -> None:
    if not SPECTRAL_FIELDS or len(set(SPECTRAL_FIELDS)) != len(SPECTRAL_FIELDS):
        raise ValueError("Select unique, nonempty SPECTRAL_FIELDS.")
    if set(SPECTRAL_FIELDS) - FIELD_LABELS.keys():
        raise ValueError("Unknown spectral field.")
    if SPECTRAL_N_BINS < 2 or SPECTRAL_BATCH_SIZE < 1:
        raise ValueError("Invalid spectral bin count or batch size.")
    if not 0 < HIGH_FREQ_THRESHOLD < 1:
        raise ValueError("HIGH_FREQ_THRESHOLD must lie between 0 and 1.")
    if SAMPLE_WITHIN_INIT is not None and SAMPLE_WITHIN_INIT < 0:
        raise ValueError("SAMPLE_WITHIN_INIT must be a nonnegative position.")
    for channels in (INPUT_CHANNELS, TARGET_CHANNELS):
        if channels is not None and (
            not channels or len(set(channels)) != len(channels) or min(channels) < 0
        ):
            raise ValueError("Channel positions must be unique and nonnegative.")
    if (PLOT_SELECTED_TIMES or PLOT_SELECTED_FILTERED_FIELDS) and not WANTED_TIMES:
        raise ValueError("Set WANTED_TIMES for selected-time plots.")
    if WANTED_TIMES is not None and not pd.DatetimeIndex(pd.to_datetime(WANTED_TIMES)).is_unique:
        raise ValueError("WANTED_TIMES must contain unique initialization times.")
    if (PLOT_BEST_WORST_SPECTRA or PLOT_SPEARMAN_VS_WAVENUMBER) and not COMPUTE_PERFORMANCE:
        raise ValueError("Performance plots require COMPUTE_PERFORMANCE=True.")
    if N_BEST_TIMESTEPS < 0 or N_WORST_TIMESTEPS < 0:
        raise ValueError("Extrema counts must be nonnegative.")
    if COMPUTE_PERFORMANCE and (
        not is_deterministic(PERFORMANCE_METRIC)
        or "anom" in PERFORMANCE_METRIC
        or PERFORMANCE_METRIC == "acc"
    ):
        raise ValueError("Select a deterministic physical metric not requiring climatologies.")
    if PLOT_SELECTED_FILTERED_FIELDS:
        if not FILTER_FIELDS or set(FILTER_FIELDS) - FIELD_LABELS.keys():
            raise ValueError("Select valid FILTER_FIELDS.")
        if not any((PLOT_ORIGINAL_FIELDS, PLOT_LOWPASS_FIELDS, PLOT_HIGHPASS_FIELDS, PLOT_HIGHFREQ_RMS_FIELDS)):
            raise ValueError("Select at least one Fourier-map component.")
        if not 0 < FILTER_FIELD_QUANTILE <= 1 or HIGHFREQ_RMS_SIGMA <= 0:
            raise ValueError("Invalid Fourier-map quantile or RMS smoothing sigma.")


def resolve_interpolation(s: Settings) -> bool:
    return s.interpolate_analysis if INTERPOLATE_ANALYSIS is None else INTERPOLATE_ANALYSIS


def get_spatial_dims(obj: xr.Dataset | xr.DataArray) -> tuple[str, str]:
    dims = obj.earthml.guessed_dims
    lat, lon = dims.latitude, dims.longitude
    if lat is None or lon is None:
        raise ValueError("Could not determine latitude/longitude dimensions.")
    return lat, lon


def get_time_dim(obj: xr.Dataset | xr.DataArray) -> str:
    dim = obj.earthml.guessed_dims.time
    if dim is None:
        raise ValueError("Could not determine initialization time dimension.")
    if not obj.get_index(dim).is_unique:
        raise ValueError("Initialization timestamps must be unique.")
    return dim


def subset_spectral_region(ds: xr.Dataset) -> xr.Dataset:
    """Select a contiguous rectangular grid, preserving FFT grid adjacency."""
    lat_dim, lon_dim = get_spatial_dims(ds)
    if LAT_RANGE is not None:
        low, high = sorted(LAT_RANGE)
        lat = ds[lat_dim].values
        ds = ds.isel({lat_dim: np.flatnonzero((lat >= low) & (lat <= high))})
    if LON_RANGE is not None:
        start, end = LON_RANGE
        if abs(end - start) < 360:
            lon = np.asarray(ds[lon_dim].values, dtype=float)
            offset = (lon - start) % 360
            width = (end - start) % 360
            selected = np.flatnonzero(offset <= width + 1e-8)
            # Order in the requested west-to-east interval, including seam crossings.
            order = np.argsort(offset[selected], kind="stable")
            ds = ds.isel({lon_dim: selected[order]})
    for dim in (lat_dim, lon_dim):
        coord = np.asarray(ds[dim].values, dtype=float)
        if coord.ndim != 1 or coord.size < 2 or not np.isfinite(coord).all():
            raise ValueError(f"Spectra require at least two finite grid points along {dim}.")
        # Unwrap longitude before checking adjacency; keep original labels for alignment.
        values = np.rad2deg(np.unwrap(np.deg2rad(coord))) if dim == lon_dim else coord
        steps = np.diff(values)
        if steps[0] == 0 or not np.allclose(steps, steps[0], rtol=1e-3, atol=1e-5):
            raise ValueError(f"Spectral region is not a contiguous regular grid along {dim}.")
    return ds


def select_sample(ds: xr.Dataset) -> xr.Dataset:
    if "neural_member" in ds.dims:
        raise ValueError("Select NEURAL_MEMBER explicitly for normalized spectra.")
    n = ds.sizes.get("sample_within_init", 1)
    if SAMPLE_WITHIN_INIT is None:
        return ds
    if SAMPLE_WITHIN_INIT >= n:
        raise ValueError(f"SAMPLE_WITHIN_INIT={SAMPLE_WITHIN_INIT} outside [0, {n - 1}].")
    if "sample_within_init" not in ds.dims:
        return ds
    return ds.isel(sample_within_init=[SAMPLE_WITHIN_INIT])


def iter_channel_fields(
    ds: xr.Dataset,
    names: Sequence[FieldName],
) -> Iterator[tuple[str, int, str, xr.DataArray]]:
    """Yield masked normalized fields with separate input/target channel axes."""
    fields = get_normalized_fields(ds=ds, baseline=SPECTRAL_BASELINE, apply_masks=True)
    for name in names:
        da = fields.get(name)
        if da is None:
            raise ValueError(f"Spectral field {name!r} is unavailable.")
        dim = "input_channel" if name == "input" else "target_channel"
        if dim not in da.dims:
            raise ValueError(f"Missing {dim!r} for {name!r}.")
        positions = INPUT_CHANNELS if name == "input" else TARGET_CHANNELS
        positions = range(da.sizes[dim]) if positions is None else positions
        for position in positions:
            if not 0 <= position < da.sizes[dim]:
                raise ValueError(f"{dim} position {position} is unavailable for {name!r}.")
            channel = int(da[dim].values[position])
            coord_name = f"{dim}_name"
            channel_name = str(da[coord_name].values[position]) if coord_name in da.coords else str(channel)
            selected = da.isel({dim: position}, drop=True)
            if "sample_within_init" not in selected.dims:
                selected = selected.expand_dims(sample_within_init=[0])
            if not selected.get_index("sample_within_init").is_unique:
                raise ValueError("Sample identifiers must be unique.")
            yield name, channel, channel_name, selected


def wanted_times(ds: xr.Dataset) -> pd.DatetimeIndex:
    times = pd.DatetimeIndex(ds[get_time_dim(ds)].values)
    if WANTED_TIMES is None:
        return times[:0]
    requested = pd.DatetimeIndex(pd.to_datetime(WANTED_TIMES))
    missing = requested.difference(times)
    if len(missing):
        print(f"WARNING: selected times unavailable: {missing.tolist()}")
    return requested[requested.isin(times)]

# ==========================================================
# Spectral collection
# ==========================================================

def collect_radial_spectra(
    ds: xr.Dataset,
    leadtime: int,
) -> pd.DataFrame:
    """Read fields in blocks and use the shared float64 single-field FFT."""
    time_dim = get_time_dim(ds)
    lat, lon = get_spatial_dims(ds)
    sample_dim = "sample_within_init"
    frames = []
    centers = (np.arange(SPECTRAL_N_BINS, dtype=float) + 0.5) / SPECTRAL_N_BINS

    for name, channel, channel_name, da in iter_channel_fields(ds, SPECTRAL_FIELDS):
        keep = {time_dim, sample_dim, lat, lon}
        extra = [dim for dim in da.dims if dim not in keep]
        if any(da.sizes[dim] != 1 for dim in extra):
            raise ValueError(f"Unexpected spectral field dimensions: {da.dims}")

        da = da.squeeze(dim=extra, drop=True).transpose(time_dim, sample_dim, lat, lon)
        samples = da[sample_dim].values

        for start in tqdm(
            range(0, da.sizes[time_dim], SPECTRAL_BATCH_SIZE),
            desc=f"{name} / channel {channel}",
            unit="batch",
        ):
            block = da.isel({time_dim: slice(start, start + SPECTRAL_BATCH_SIZE)}).load()
            times = pd.DatetimeIndex(block[time_dim].values)

            for i, time in enumerate(times):
                for j, sample in enumerate(samples):
                    field = block.isel({time_dim: i, sample_dim: j}, drop=True)

                    _, power = radial_power_spectrum_dataarray(
                        field,
                        n_bins=SPECTRAL_N_BINS,
                        remove_spatial_mean=REMOVE_SPATIAL_MEAN,
                        apply_hann_window=APPLY_HANN_WINDOW,
                        normalize_power=NORMALIZE_POWER,
                    )

                    # Use the same bin keys for every sample, floating-point rounding must not split groups
                    frames.append(pd.DataFrame({
                        "split": PLOT_SPLIT,
                        "leadtime": leadtime,
                        "field": name,
                        "channel": channel,
                        "channel_name": channel_name,
                        "time": time,
                        sample_dim: int(sample),
                        "wavenumber": centers,
                        "power": power,
                    }))

    if not frames:
        raise ValueError("No spectral samples selected")

    return pd.concat(frames, ignore_index=True)

# ==========================================================
# Physical performance
# ==========================================================

def calculate_performance(s: Settings, leadtime: int, normalized: xr.Dataset) -> pd.DataFrame:
    """Evaluate physical FC/MLFC ensemble means on the normalized spectral grid."""
    lat_range, lon_range = resolve_spatial_range(s)
    fc, an, mlfc = get_and_subset_datasets(
        s,
        leadtime_units=LeadtimeUnit(s.leadtime_unit),
        lat_range=lat_range,
        lon_range=lon_range,
        time_range=select_time_range(s, PLOT_SPLIT),
        interpolate=resolve_interpolation(s),
        build_analysis=BUILD_ANALYSIS,
    )
    if mlfc is None:
        raise ValueError("MLFC is required for physical performance.")
    if "neural_member" in mlfc.dims:
        if NEURAL_MEMBER is None:
            raise ValueError("Select NEURAL_MEMBER explicitly for physical performance.")
        mlfc = mlfc.sel(neural_member=NEURAL_MEMBER, drop=True)
    elif NEURAL_MEMBER is not None:
        raise ValueError("Physical predictions have no neural_member dimension.")

    lead_dim = mlfc.earthml.guessed_dims.leadtime
    if lead_dim is None or mlfc.sizes[lead_dim] != len(s.leadtimes):
        raise ValueError("Corrected leadtimes do not match experiment settings.")
    if lead_dim in mlfc.coords and set(mlfc[lead_dim].values) == set(s.leadtimes):
        mlfc = mlfc.sel({lead_dim: s.leadtimes})
    else:
        # Saved corrected outputs may use positional leadtime labels.
        if lead_dim in mlfc.coords and not np.array_equal(mlfc[lead_dim].values, np.arange(len(s.leadtimes))):
            raise ValueError("Unexpected corrected leadtime labels.")
        mlfc = mlfc.assign_coords({lead_dim: s.leadtimes})

    norm_lat, norm_lon = get_spatial_dims(normalized)
    norm_time = get_time_dim(normalized)
    times = pd.DatetimeIndex(normalized[norm_time].values)

    def prepare(
        ds: xr.Dataset,
        var: str,
    ) -> xr.DataArray:
        da = ds[var]
        dims = da.earthml.guessed_dims
        time, lead = get_time_dim(da), dims.leadtime
        lat, lon = get_spatial_dims(da)
        if lead is None:
            raise ValueError("Missing physical leadtime dimension.")
        if dims.realization is not None and dims.realization in da.dims:
            da = da.mean(dims.realization, skipna=True, keep_attrs=True)

        # Match the exact normalized spatial grid and evaluation timestamps
        # Longitudes may differ only by their coordinate convention
        da = da.assign_coords({lon: np.asarray(da[lon].values) % 360})
        if not da.get_index(lon).is_unique:
            raise ValueError("Physical longitude labels are not unique modulo 360.")

        da = da.sel({
            time: times,
            lead: [leadtime],
            lat: normalized[norm_lat].values,
            lon: np.asarray(normalized[norm_lon].values) % 360,
        })
        da = da.assign_coords({lon: normalized[norm_lon].values})

        rename = {old: new for old, new in ((time, norm_time), (lat, norm_lat), (lon, norm_lon), (lead, "leadtime")) if old != new}
        da = da.rename(rename)

        if set(da.dims) != {norm_time, norm_lat, norm_lon, "leadtime"}:
            raise ValueError(f"Unexpected physical performance dimensions: {da.dims}")

        return da.rename(s.var_fc)

    baseline, target, corrected = xr.align(
        prepare(fc, s.var_fc),
        prepare(an, s.var_an),
        prepare(mlfc, s.var_fc),
        join="exact",
    )
    valid = np.isfinite(baseline) & np.isfinite(target) & np.isfinite(corrected)
    baseline, target, corrected = (da.where(valid).to_dataset() for da in (baseline, target, corrected))
    period = ClimPeriod(s.clim_period)

    kwargs = {
        "an": target,
        "var": s.var_fc,
        "metric_kind": "timeseries",
        "leadtime_agg": "single",
        "realization_agg": True,
        "an_clim": None,
        "fc_clim": None,
        "metrics": get_required_improvement_metrics([PERFORMANCE_METRIC], improvement_units=(PERFORMANCE_IMPROVEMENT_UNIT,)),
        "clim_period": period,
        "period_reference": "init",
        "period_dim": f"init_{period.value}",
        "periods_requested": ["all"],
        "leadtime_agg_coord": "leadtime",
        "leadtime_windows": s.seasonal_leadtime_windows,
        "leadtime_unit": LeadtimeUnit(s.leadtime_unit),
        "align": False,
        "fair_correction": False,
    }

    baseline_metrics = get_metrics(fc=baseline, **kwargs)
    corrected_metrics = get_metrics(fc=corrected, **kwargs)

    improvements = build_metric_improvements(
        baseline_metrics, corrected_metrics,
        metric=PERFORMANCE_METRIC,
        baseline_model="fc", target_model="mlfc",
        improvement_units=(PERFORMANCE_IMPROVEMENT_UNIT,),
    )

    if len(improvements) != 1:
        raise ValueError(f"Expected one performance improvement, got {list(improvements)}.")

    improvement = next(iter(improvements.values()))
    time_dim = get_time_dim(improvement)
    extra = [dim for dim in improvement.dims if dim != time_dim]
    if any(improvement.sizes[dim] != 1 for dim in extra):
        raise ValueError(f"Unexpected performance metric dimensions: {improvement.dims}")
    improvement = improvement.squeeze(dim=extra, drop=True)

    result = pd.DataFrame({
        "time": pd.to_datetime(improvement[time_dim].values),
        "metric_improvement": improvement.values,
    })

    return result.sort_values("time").reset_index(drop=True)


def get_performance_extrema(
    metric: pd.DataFrame,
) -> pd.DataFrame:
    """Rank finite initialization scores, with disjoint best and worst groups."""
    ranked = metric.loc[np.isfinite(metric["metric_improvement"])].sort_values(
        "metric_improvement", ascending=True, kind="stable",
    )

    n_worst = min(N_WORST_TIMESTEPS, len(ranked))
    n_best = min(N_BEST_TIMESTEPS, len(ranked) - n_worst)

    groups = []
    for name, count, part in (
        ("worst", n_worst, ranked.head(n_worst)),
        ("best", n_best, ranked.tail(n_best).iloc[::-1]),
    ):
        if count:
            groups.append(part.assign(extreme=name, rank=np.arange(1, count + 1)))

    if not groups:
        return pd.DataFrame(columns=["time", "metric_improvement", "extreme", "rank"])

    return pd.concat(groups, ignore_index=True)

# ==========================================================
# Spectral figures
# ==========================================================

def should_render(path: Path) -> bool:
    return REGENERATE_PLOTS or not path.exists()

def save_figure(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")

def format_spectrum_axes(
    ax: Axes,
    title: str,
) -> None:
    if PLOT_POWER_LOG_SCALE:
        ax.set_yscale("log")
    ax.axvline(HIGH_FREQ_THRESHOLD, linestyle=":", color="black", linewidth=1, label=f"high-k threshold = {HIGH_FREQ_THRESHOLD:g}")
    ax.set_xlabel("Normalized radial spatial wavenumber")
    ax.set_ylabel("Power fraction per radial bin" if NORMALIZE_POWER else "Radial-bin power")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)


def plot_selected_time_spectra(
    spectra: pd.DataFrame,
    extrema: pd.DataFrame,
    *,
    title: str,
    out_file: Path,
) -> None:
    if WANTED_TIMES is None or not should_render(out_file):
        return
    selected = spectra.loc[spectra["time"].isin(pd.to_datetime(WANTED_TIMES))]
    if selected.empty:
        return
    tags = {row.time: f"{row.extreme[0].upper()}{row.rank}" for row in extrema.itertuples()}
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    try:
        for (time, sample), group in selected.groupby(["time", "sample_within_init"], sort=True):
            group = group.sort_values("wavenumber")
            prefix = f"{tags[time]} " if time in tags else ""
            ax.plot(group["wavenumber"], group["power"], label=f"{prefix}{time:%Y-%m-%d %H:%M} · sample {sample}")
        format_spectrum_axes(ax, title)
        save_figure(fig, out_file)

    finally:
        plt.close(fig)


def plot_spectrum_summary(
    summary: pd.DataFrame,
    *,
    title: str,
    out_file: Path,
) -> None:
    if summary.empty or not should_render(out_file):
        return

    groups = summary.groupby("extreme", sort=False) if "extreme" in summary else [("all times", summary)]

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    try:
        for label, group in groups:
            group = group.sort_values("wavenumber")
            x = group["wavenumber"].to_numpy(dtype=float)
            line, = ax.plot(x, group["median"].to_numpy(dtype=float), linewidth=2, label=f"{label} median")
            ax.fill_between(x, group["q25"].to_numpy(dtype=float), group["q75"].to_numpy(dtype=float), color=line.get_color(), alpha=0.18, linewidth=0, label=f"{label} IQR")
        format_spectrum_axes(ax, title)
        save_figure(fig, out_file)

    finally:
        plt.close(fig)


def plot_spearman(
    correlation: pd.DataFrame,
    *,
    title: str,
    out_file: Path,
) -> None:
    if correlation.empty or not should_render(out_file):
        return

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    try:
        ax.plot(correlation["wavenumber"], correlation["rho"], linewidth=1.5)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(HIGH_FREQ_THRESHOLD, color="black", linestyle=":", linewidth=1)
        ax.set(xlabel="Normalized radial spatial wavenumber", ylabel="Spearman ρ", ylim=(-1, 1), title=title)
        ax.grid(alpha=0.3)
        save_figure(fig, out_file)

    finally:
        plt.close(fig)


def plot_radial_spectra(
    raw: pd.DataFrame,
    by_time: pd.DataFrame,
    metric: pd.DataFrame,
    extrema: pd.DataFrame,
    output_dir: Path,
) -> None:
    for (field, channel), current in by_time.groupby(["field", "channel"], sort=False):
        channel_dir = output_dir / str(field) / f"channel_{channel}"
        channel_dir.mkdir(parents=True, exist_ok=True)
        channel_name = current["channel_name"].iloc[0]
        title = f"{FIELD_LABELS[field]} · {channel_name} · {PLOT_SPLIT}"

        if PLOT_SELECTED_TIMES:
            selected = raw.loc[(raw["field"] == field) & (raw["channel"] == channel)]
            plot_selected_time_spectra(selected, extrema, title=title, out_file=channel_dir / "selected_times_radial_spectra.png")

        if PLOT_ALL_TIMES_MEDIAN:
            summary = summarize_spectra(current, group_columns=[], power_column="power")
            summary.to_csv(channel_dir / "all_times_spectrum_summary.csv", index=False)
            plot_spectrum_summary(summary, title=title, out_file=channel_dir / "all_times_median_radial_spectrum.png")

        if PLOT_BEST_WORST_SPECTRA and not extrema.empty:
            tagged = current.merge(extrema[["time", "extreme"]], on="time", how="inner", validate="many_to_one")
            summary = summarize_spectra(tagged, group_columns=["extreme"], power_column="power")
            summary.to_csv(channel_dir / "best_vs_worst_spectrum_summary.csv", index=False)
            plot_spectrum_summary(summary, title=f"Best vs worst · {title}", out_file=channel_dir / "best_vs_worst_radial_spectra.png")

        if PLOT_SPEARMAN_VS_WAVENUMBER and not metric.empty:
            joined = current.merge(metric, on="time", how="left", validate="many_to_one")
            correlation = spearman_vs_wavenumber(joined, sample_keys=("time",), power_column="power")
            correlation.to_csv(channel_dir / "spearman_vs_spatial_wavenumber.csv", index=False)
            plot_spearman(correlation, title=f"{title} · {PERFORMANCE_METRIC} improvement", out_file=channel_dir / "spearman_vs_spatial_wavenumber.png")

# ==========================================================
# Fourier-filtered spatial fields
# ==========================================================

def get_fourier_components(
    field: xr.DataArray,
) -> dict[str, xr.DataArray]:
    """Do not apply the spectral Hann window to reconstructed maps."""
    values = torch.as_tensor(np.asarray(field.values, dtype=float))
    mask = torch.isfinite(values)
    result = {"original": field.copy(deep=True)} if PLOT_ORIGINAL_FIELDS else {}

    if PLOT_LOWPASS_FIELDS or PLOT_HIGHPASS_FIELDS or PLOT_HIGHFREQ_RMS_FIELDS:
        low, high = fourier_scale_components(values, mask, threshold=HIGH_FREQ_THRESHOLD, remove_spatial_mean=REMOVE_SPATIAL_MEAN)
        if PLOT_LOWPASS_FIELDS:
            result["lowpass"] = field.copy(data=low.numpy())
        if PLOT_HIGHPASS_FIELDS:
            result["highpass"] = field.copy(data=high.numpy())
        if PLOT_HIGHFREQ_RMS_FIELDS:
            rms = high_frequency_rms(high, mask, sigma=HIGHFREQ_RMS_SIGMA)
            result["high_frequency_rms"] = field.copy(data=rms.numpy())

    return result


def get_shared_limit(fields: Sequence[xr.DataArray], *, positive: bool) -> float | None:
    arrays = [np.asarray(da.values, dtype=float).ravel() for da in fields]
    values = np.concatenate(arrays)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    if positive:
        values = values[values >= 0]
        if not values.size:
            return None
    else:
        values = np.abs(values)
    limit = float(np.quantile(values, FILTER_FIELD_QUANTILE))
    return limit if limit > 0 else max(float(values.max()), 1e-12)


def plot_filtered_fields(ds: xr.Dataset, extrema: pd.DataFrame, output_dir: Path) -> None:
    times = wanted_times(ds)
    if times.empty:
        return
    time_dim = get_time_dim(ds)
    spatial_dims = get_spatial_dims(ds)
    tags = {row.time: f"{row.extreme[0].upper()}{row.rank}" for row in extrema.itertuples()}
    for name, channel, channel_name, da in iter_channel_fields(ds.sel({time_dim: times}), FILTER_FIELDS):
        components: dict[str, list[tuple[pd.Timestamp, int, xr.DataArray]]] = {}
        for time in times:
            for sample in da["sample_within_init"].values:
                field = da.sel({time_dim: time, "sample_within_init": sample}, drop=True)
                extra = [dim for dim in field.dims if dim not in spatial_dims]
                if any(field.sizes[dim] != 1 for dim in extra):
                    raise ValueError(f"Unexpected Fourier-map dimensions: {field.dims}")
                field = field.squeeze(dim=extra, drop=True).transpose(*spatial_dims).load()
                for component, result in get_fourier_components(field).items():
                    components.setdefault(component, []).append((time, int(sample), result))
        for component, entries in components.items():
            positive = component == "high_frequency_rms"
            limit = get_shared_limit([entry[2] for entry in entries], positive=positive)
            if limit is None:
                continue
            for time, sample, field in entries:
                if not np.isfinite(field.values).any():
                    continue
                path = output_dir / "filtered_fields" / name / f"channel_{channel}" / component / f"{time:%Y%m%dT%H%M%S}_sample_{sample}.png"
                if not should_render(path):
                    continue
                prefix = f"{tags[time]} · " if time in tags else ""
                plot_spatial_map(
                    field,
                    out_file=path,
                    spatial_dims=spatial_dims,
                    title=f"{prefix}{FIELD_LABELS[name]} · {channel_name} · {component}\n{time:%Y-%m-%d %H:%M} · sample {sample}",
                    colorbar_label="Normalized units",
                    plot_type=FILTER_PLOT_TYPE,
                    cmap=FILTER_RMS_CMAP if positive else FILTER_PLOT_CMAP,
                    vmin=0 if positive else -limit,
                    vmax=limit,
                    levels=FILTER_PLOT_LEVELS,
                    figsize=FILTER_PLOT_FIGSIZE,
                    dpi=DPI,
                )

# ==========================================================
# Experiment orchestration
# ==========================================================

def get_output_dir(
    s: Settings,
    leadtime: int,
) -> Path:
    return (
        s.plot_dir / "normalized" / "radial_spectra" / PLOT_SPLIT
        / f"leadtime_{safe_label(leadtime)}"
        / f"lat_{safe_label(LAT_RANGE)}_lon_{safe_label(LON_RANGE)}"
        / f"{NORMALIZED_SOURCE}_{SPECTRAL_BASELINE}_neural_{safe_label(NEURAL_MEMBER)}_sample_{safe_label(SAMPLE_WITHIN_INIT)}"
        / f"bins_{SPECTRAL_N_BINS}_mean_removed_{int(REMOVE_SPATIAL_MEAN)}_hann_{int(APPLY_HANN_WINDOW)}_normalized_{int(NORMALIZE_POWER)}_threshold_{HIGH_FREQ_THRESHOLD:g}"
        / (f"performance_{PERFORMANCE_METRIC}_{safe_label(PERFORMANCE_IMPROVEMENT_UNIT)}" if COMPUTE_PERFORMANCE else "no_performance")
    )


def process_leadtime(
    s: Settings,
    leadtime: int,
) -> None:
    print(f"{s.output_name}: normalized spectra, {PLOT_SPLIT}, leadtime={leadtime} {s.leadtime_unit}")
    output_dir = get_output_dir(s, leadtime)
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = get_normalized_dataset(
        s=s,
        split=PLOT_SPLIT,
        leadtime=leadtime,
        neural_member=NEURAL_MEMBER,
        source=NORMALIZED_SOURCE,
        interpolate_analysis=resolve_interpolation(s),
        allow_refit=ALLOW_NORMALIZER_REFIT,
    )

    try:
        selected = select_sample(subset_spectral_region(ds))
        raw = collect_radial_spectra(selected, leadtime)
        by_time = aggregate_spectra_by_time(raw, group_columns=["split", "leadtime", "field", "channel", "channel_name"], power_column="power")
        raw.to_csv(output_dir / "radial_power_spectra_samples.csv", index=False)
        by_time.to_csv(output_dir / "radial_power_spectra_by_time.csv", index=False)
        metric = pd.DataFrame()
        extrema = pd.DataFrame(columns=["time", "metric_improvement", "extreme", "rank"])

        if COMPUTE_PERFORMANCE:
            metric = calculate_performance(s, leadtime, selected)
            extrema = get_performance_extrema(metric)
            metric.to_csv(output_dir / "metric_improvement.csv", index=False)
            extrema.to_csv(output_dir / "performance_extrema.csv", index=False)

        metadata = {
            "normalized_source": ds.attrs.get("normalized_source", NORMALIZED_SOURCE),
            "spectral_baseline": SPECTRAL_BASELINE,
            "neural_member": NEURAL_MEMBER,
            "sample_within_init_position": SAMPLE_WITHIN_INIT,
            "input_channel_positions": INPUT_CHANNELS,
            "target_channel_positions": TARGET_CHANNELS,
            "spectral_fields": SPECTRAL_FIELDS,
            "n_bins": SPECTRAL_N_BINS,
            "remove_spatial_mean": REMOVE_SPATIAL_MEAN,
            "apply_hann_window": APPLY_HANN_WINDOW,
            "normalize_power": NORMALIZE_POWER,
            "high_frequency_threshold": HIGH_FREQ_THRESHOLD,
            "performance_metric": PERFORMANCE_METRIC if COMPUTE_PERFORMANCE else None,
            "performance_improvement_unit": PERFORMANCE_IMPROVEMENT_UNIT if COMPUTE_PERFORMANCE else None,
            "performance_baseline": "physical_fc_ensemble_mean" if COMPUTE_PERFORMANCE else None,
            "interpolate_analysis": resolve_interpolation(s),
        }

        (output_dir / "spectra_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        plot_radial_spectra(
            raw,
            by_time,
            metric,
            extrema,
            output_dir,
        )

        if PLOT_SELECTED_FILTERED_FIELDS:
            plot_filtered_fields(selected, extrema, output_dir)

    finally:
        ds.close()


def main() -> None:
    validate_configuration()
    _, settings = get_selection()
    for s in settings:
        for leadtime in select_leadtimes(s, wanted_leadtimes=LEADTIMES):
            process_leadtime(s, leadtime)


if __name__ == "__main__":
    main()
