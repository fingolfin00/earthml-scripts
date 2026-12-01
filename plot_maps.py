from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
import xarray as xr

import earthml
from earthml import (
    Settings,
    ClimPeriod,
    FieldName,
    AggFieldName,
    TimeRangeSplit,
    Fields,
    get_experiment_configs,
    get_physical_fields,
    get_physical_anomaly_fields,
    get_normalized_dataset,
    get_normalized_fields,
    select_leadtimes,
)

from earthml.plots import (
    safe_label,
    plot_field_map,
    FieldModel,
    VARIABLE_UNITS,
)

from locations import CITY_LOCATIONS, SEA_LOCATIONS


# ============================================================================
# Definitions
# ============================================================================

class ColorScale(TypedDict):
    vmin: float | None
    vmax: float | None
    quantile: float
    centered: bool

# ============================================================================
# Configuration
# ============================================================================

# Seasonal
EXP_NAME = "experiments"
# EXP_NAME = "experiment_new"

# Weather
# EXP_NAME = "weather_atmo"
# EXP_NAME = "weather_atmo_architecture"
# EXP_NAME = "weather_atmo_encoding"
# EXP_NAME = "weather_atmo_normalization"
# EXP_NAME = "weather_atmo_variables"
# EXP_NAME = "weather_atmo_normalization_ablation"
# EXP_NAME = "weather_atmo_sample_independent"
# EXP_NAME = "weather_atmo_orography"
# EXP_NAME = "weather_atmo_one_year_test"

EXPERIMENTS_ROOT = Path(
    f"/Users/jacopodallaglio/ML/training/seasonal/{EXP_NAME}"
    # f"/work/cmcc/jd19424/ML/MLBC/experiments/{EXP_NAME}"
)

OUTPUT_ROOT = Path(
    f"/Users/jacopodallaglio/ML/training/seasonal/{EXP_NAME}"
    # f"/work/cmcc/jd19424/ML/MLBC/plots/{EXP_NAME}"
)

REGENERATE_PLOTS = True
BUILD_ANALYSIS = True
# INTERPOLATE = True # seasonal
INTERPOLATE = False # weather

NORMALIZED = True

NORMALIZED_SOURCE: Literal[
    "saved",
    "reconstructed",
    "auto",
] = "reconstructed"

ALLOW_NORMALIZER_REFIT = True

NEURAL_MEMBER: int | None = None

PLOT_FIELDS: tuple[FieldName, ...] = (
    # Full fields
    "input",                        # network input in normalized mode
    "baseline",                     # baseline in target space
    "target",                       # training target in normalized mode
    "corrected",                    # saved normalized NN prediction, or physical ML forecast
    # Errors and corrections
    "input_error",                  # baseline - an
    "corrected_error",              # mlfc - an
    "ideal_correction",             # an - baseline
    "correction",                   # mlfc - baseline = (mlfc - an) - (baseline - an)
    "input_squared_error",          # (baseline - an)^2
    "corrected_squared_error",      # (mlfc - an)^2
    "squared_error_improvement",    # (mlfc - an)^2 - (baseline - an)^2  (negative sign mean improvement)

    # # Anomalies
    # "input_anomaly",                # fc - fc_clim
    # "target_anomaly",               # an - an_clim
    # "corrected_anomaly",            # mlfc - mlfc_clim
)

AGGREGATED_FIELDS: tuple[AggFieldName, ...] = (
    "mean_absolute_correction",
    "mean_absolute_positive_correction",
    "mean_absolute_negative_correction",
)

PHYSICAL_ANOMALIES = False

CLIM_TIME_RANGE: TimeRangeSplit | tuple[str, str] = "train"
# CLIM_TIME_RANGE: TimeRangeSplit | tuple[str, str] = "train_val"
CLIM_PERIOD: ClimPeriod = ClimPeriod.MONTH
# CLIM_PERIOD: ClimPeriod = ClimPeriod.HOUR
CLIM_ROLLING_WINDOW: int | None = None

# ----------------------------------------------------------
# Experiment selection
# ----------------------------------------------------------

VARIABLES = [
    # Atmosphere
    # "mslp",
    "t2m",
    # "d2m",
    # "u10",
    # "v10",
    # "sst",
    # "tprate",
    # "tcc",

    # Ocean
    # "mlotst",
    # "ssh",
    # "sss",
    # "t20d",
]

REGIONS = [
    # "ConUS",
    # "Europe",
    # "Pacific",
    "World",
    # None,
]

FILTERS = dict(
    net_name="SmaAt_UNet",
    target_mode="residual",
    # loss_name="GeoMaskedMSELoss",
    # train_subsamples=264,
    # normalization_input_mean="sample",
    # normalization_input_std="sample",
    # normalization_target_mean=0,
    # normalization_target_std="channel",
    # extra_input_variables=(),
    # extra_suffix_folder="depth5_baseC64RR16_KS5_smaaunet",
    # extra_suffix_folder="baseC64RR8_smaaunet",
)

# LEADTIMES: list[int] | None = [72]
LEADTIMES: list[int] | None = None # all experiment leadtimes

# ----------------------------------------------------------
# Time selection
# ----------------------------------------------------------

TIME_SPLIT: TimeRangeSplit = "test"
# "train", "val", "test", "train_val", "full"

INFERENCE_PERIOD: TimeRangeSplit | tuple[str, str] | None = None
# None -> default split stores; otherwise use inference/<start>_<end>/test_{corrected,normalized}.zarr
# INFERENCE_PERIOD = ("2025-01-01", "2025-05-12")
# INFERENCE_PERIOD = ("2025-01-01T00:00:00", "2025-01-01T00:00:00")

# Initialization times to plot. None -> all times in the selected split
WANTED_TIMES: list[str] | None = [
    "2023-04-01T00:00:00",
]
# WANTED_TIMES: list[str] | None = None

# If one initialization corresponds to multiple dataset samples, for example
# when realizations are samples:
#   None -> plot all matching samples
#   int  -> plot only this sample within each initialization (0-based)
SAMPLE_WITHIN_INIT: int | None = None

# Channels to plot. None -> all available channels.
# In normalized mode input includes ALL channels actually passed to the NN,
# including additional forecast variables and encoding channels.
PLOT_INPUT_CHANNELS: list[int] | None = None
PLOT_TARGET_CHANNELS: list[int] | None = None

# Optional spatial subset applied only for plotting
LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None

# Central degradation box
# LAT_RANGE = (30, 45)
# LON_RANGE = (-108, -90)

# Plot appearance
PLOT_TYPE = "pcolormesh"
PLOT_FIGSIZE = (12, 8)

# PLOT_CMAP = "bids:viridis_r"
# PLOT_CMAP = "cmasher:torch_r"
# PLOT_CMAP = "google:turbo"
PLOT_CMAP = "crameri:batlowW_r"
# PLOT_CMAP = "yorick:ncar_r" # interesting
# PLOT_CMAP = "chrisluts:I_Red"
# PLOT_CMAP = "cmasher:sunburst_r"

# PLOT_CMAP_CENTERED = "cmocean:balance"
PLOT_CMAP_CENTERED = "crameri:vik"

PLOT_LEVELS = 21
PLOT_TITLE = True
PLOT_LABELS = True

TITLE_SIZE = None
LABEL_SIZE = None
TICK_SIZE = None

DPI = 300

PLOT_SCALES: dict[str, dict[FieldName | AggFieldName, ColorScale]] = {
    "normalized": {
        "input": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "baseline": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "target": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "corrected": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "input_error": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "corrected_error": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "ideal_correction": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "correction": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "input_squared_error": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "corrected_squared_error": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "squared_error_improvement": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "mean_absolute_correction": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_positive_correction": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_negative_correction": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
    },
    "physical": {
        "input": dict(vmin=None, vmax=None, quantile=0.99, centered=False),
        "baseline": dict(vmin=None, vmax=None, quantile=0.99, centered=False),
        "target": dict(vmin=None, vmax=None, quantile=0.99, centered=False),
        "corrected": dict(vmin=None, vmax=None, quantile=0.99, centered=False),
        "input_error": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "corrected_error": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "ideal_correction": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "correction": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "input_squared_error": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "corrected_squared_error": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "squared_error_improvement": dict(vmin=None, vmax=None, quantile=0.99, centered=True),
        "mean_absolute_correction": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_positive_correction": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_negative_correction": dict(vmin=0.0, vmax=None, quantile=0.99, centered=False),
    },
}

PLOT_TITLE_STRFTIME = "%d.%m.%Y %H:%M"

# ============================================================================
# Main
# ============================================================================

def main() -> None:
    settings = get_experiment_configs(
        EXPERIMENTS_ROOT,
        var_fc=set(VARIABLES),
        region_name=set(REGIONS),
        **FILTERS,
    )

    if not settings:
        raise RuntimeError("No matching experiments found.")

    print(f"Found {len(settings)} matching experiment(s).")

    n_saved = 0

    for s in settings:
        leadtimes = (
            [int(x) for x in s.leadtimes]
            if LEADTIMES is None
            else LEADTIMES
        )

        missing_leadtimes = set(leadtimes) - set(int(x) for x in s.leadtimes)

        if missing_leadtimes:
            raise ValueError(
                f"Requested leadtimes {sorted(missing_leadtimes)} are not "
                f"available for {s.output_name}. "
                f"Available leadtimes: {list(s.leadtimes)}"
            )

        for leadtime in leadtimes:
            print("=" * 80)
            print(
                f"{s.output_name}: {"normalized" if NORMALIZED else "physical"} "
                "input/target/corrected maps, "
                f"leadtime={leadtime}"
            )

            selected_samples = get_selected_samples(
                s=s,
                normalized=NORMALIZED,
                leadtime=leadtime,
            )

            if not selected_samples:
                continue

            n_saved += plot_fields(
                s=s,
                normalized=NORMALIZED,
                leadtime=leadtime,
                selected_samples=selected_samples,
            )

            n_saved += plot_aggregated(
                s=s,
                normalized=NORMALIZED,
                leadtime=leadtime,
                selected_samples=selected_samples,
            )

    print(f"Done. Saved {n_saved} map(s).")

# ======================================================
# Load dataset helpers
# ======================================================

def _convert_kelvin_to_celsius(
    da: xr.DataArray,
    *,
    var: str,
) -> xr.DataArray:
    unit = da.attrs.get("units") or VARIABLE_UNITS.get(var, "")

    if unit not in {"K", "Kelvin", "kelvin"}:
        return da

    da = da - 273.15
    da.attrs["units"] = "°C"

    return da


def _select_plot_channels(
    field: xr.DataArray,
    field_name: FieldName | AggFieldName,
) -> dict[int, xr.DataArray]:
    wanted_channels = (
        PLOT_INPUT_CHANNELS
        if field_name == "input"
        else PLOT_TARGET_CHANNELS
    )

    channel_dim = (
        "input_channel"
        if field_name == "input"
        else "target_channel"
    )

    if channel_dim not in field.dims:
        if wanted_channels is not None and 0 not in wanted_channels:
            return {}

        return {0: field}

    available_channels = [
        int(c) for c in field[channel_dim].values
    ]

    selected_channels = (
        available_channels
        if wanted_channels is None
        else wanted_channels
    )

    missing = set(selected_channels) - set(available_channels)

    if missing:
        raise ValueError(
            f"Invalid channels {sorted(missing)} for {field_name}. "
            f"Available channels: {available_channels}"
        )

    return {
        channel: field.sel(
            {channel_dim: channel},
            drop=True,
        )
        for channel in selected_channels
    }

# ============================================================================
# Subset helpers
# ============================================================================

def subset_spatially(field: xr.DataArray) -> xr.DataArray:
    """Apply optional latitude/longitude plotting subset"""
    lat_dim = field.earthml.guessed_dims.latitude
    lon_dim = field.earthml.guessed_dims.longitude

    if lat_dim is None or lon_dim is None:
        raise ValueError("Could not determine spatial dimensions of field.")

    if LAT_RANGE is not None:
        field = field.sel({lat_dim: _coord_slice(field[lat_dim], LAT_RANGE)})

    if LON_RANGE is not None:
        field = field.sel({lon_dim: _coord_slice(field[lon_dim], LON_RANGE)})

    return field


def _coord_slice(
    coord: xr.DataArray,
    bounds: tuple[float, float],
) -> slice:
    """Build a slice respecting ascending or descending coordinate order."""
    start, end = bounds

    if coord.size < 2:
        return slice(start, end)

    ascending = bool(coord.values[0] <= coord.values[-1])

    if ascending:
        return slice(min(start, end), max(start, end))

    return slice(max(start, end), min(start, end))

# ============================================================================
# Plotting helpers
# ============================================================================

def _get_plot_limits(
    arrays: list[xr.DataArray],
    *,
    scale: ColorScale,
) -> tuple[float, float]:
    vmin = scale["vmin"]
    vmax = scale["vmax"]

    if vmin is not None and vmax is not None:
        if vmin >= vmax:
            raise ValueError(f"Invalid color limits: {vmin=}, {vmax=}")
        return vmin, vmax

    values = np.concatenate([
        np.asarray(a.values, dtype=float).ravel()
        for a in arrays
    ])

    values = values[np.isfinite(values)]

    if values.size == 0:
        return (
            0.0 if vmin is None else vmin,
            1.0 if vmax is None else vmax,
        )

    q = scale["quantile"]

    if not 0.5 < q <= 1.0:
        raise ValueError(f"Invalid quantile: {q}")

    if scale["centered"]:
        auto_vmax = float(np.quantile(np.abs(values), q))

        if vmax is None:
            vmax = auto_vmax

        if vmin is None:
            vmin = -vmax

    else:
        if vmin is None:
            vmin = float(np.quantile(values, 1 - q))

        if vmax is None:
            vmax = float(np.quantile(values, q))

    if vmin == vmax:
        delta = max(abs(vmin) * 0.01, 1e-6)

        if scale["centered"]:
            vmin, vmax = -delta, delta
        else:
            vmax = vmin + delta

    elif vmin > vmax:
        raise ValueError(
            f"Invalid color limits: {vmin=}, {vmax=}"
        )

    return vmin, vmax

# ============================================================================
# Get selected fields
# ============================================================================

def get_selected_samples(
    s: Settings,
    normalized: bool,
    leadtime: int,
) -> list[tuple[int, pd.Timestamp, int, Fields]]:
    requested_times = (
        None if WANTED_TIMES is None
        else pd.DatetimeIndex(pd.to_datetime(WANTED_TIMES)).unique().sort_values()
    )
    if requested_times is not None and requested_times.empty:
        return []

    selected_samples: list[tuple[int, pd.Timestamp, int, Fields]] = []

    # ----------------------------------------------------------
    # Normalized: select saved training/evaluation tensors only.
    # ----------------------------------------------------------
    if normalized:
        if INFERENCE_PERIOD is not None and TIME_SPLIT != "test":
            raise ValueError(
                "Set TIME_SPLIT='test' when plotting a custom inference period"
            )

        selected_splits = {
            "train": ("train",),
            "val": ("val",),
            "test": ("test",),
            "train_val": ("train", "val"),
            "full": ("train", "val", "test"),
        }[TIME_SPLIT]

        for split in selected_splits:
            ds = get_normalized_dataset(
                s=s,
                split=split,
                leadtime=leadtime,
                inference_period=INFERENCE_PERIOD,
                neural_member=NEURAL_MEMBER,
                source=NORMALIZED_SOURCE,
                interpolate_analysis=INTERPOLATE,
                allow_refit=ALLOW_NORMALIZER_REFIT,
            )

            if "neural_member" in ds.dims:
                raise ValueError(
                    "Select NEURAL_MEMBER explicitly when "
                    "plotting normalized neural ensemble fields"
                )

            available_times = pd.DatetimeIndex(ds.time.values)

            times = (
                available_times if requested_times is None
                else requested_times[requested_times.isin(available_times)]
            )

            n_per_init = int(ds.sizes.get("sample_within_init", 1))
            if SAMPLE_WITHIN_INIT is not None and not (0 <= SAMPLE_WITHIN_INIT < n_per_init):
                raise ValueError(
                    f"SAMPLE_WITHIN_INIT={SAMPLE_WITHIN_INIT} outside "
                    f"[0, {n_per_init - 1}] for {split}"
                )

            sample_indices = (
                range(n_per_init) if SAMPLE_WITHIN_INIT is None
                else (SAMPLE_WITHIN_INIT,)
            )

            for init_time in times:
                time_index = int(available_times.get_loc(init_time))

                for sample_within_init in sample_indices:
                    fields = get_normalized_fields(
                        ds=ds,
                        init_time=pd.Timestamp(init_time),
                        sample_within_init=sample_within_init,
                        apply_masks=True,
                    )

                    selected_samples.append((
                        time_index * n_per_init + sample_within_init,
                        pd.Timestamp(init_time),
                        sample_within_init,
                        fields,
                    ))

        return selected_samples

    # ----------------------------------------------------------
    # Physical: preserve original forecast/analysis/MLFC behavior
    # ----------------------------------------------------------

    physical_fields = get_physical_fields(
        s=s,
        time_range=TIME_SPLIT,
        wanted_leadtimes=[leadtime],
        wanted_times=(
            None if requested_times is None
            else [str(t) for t in requested_times]
        ),
        inference_period=INFERENCE_PERIOD,
        interpolate=INTERPOLATE,
        build_analysis=BUILD_ANALYSIS,
    )

    time_dim = physical_fields.input.earthml.guessed_dims.time
    if time_dim is None:
        raise ValueError("Could not determine physical initialization-time dimension")

    available_times = pd.DatetimeIndex(physical_fields.input[time_dim].values)
    if requested_times is None:
        requested_times = available_times.unique().sort_values()

    if PHYSICAL_ANOMALIES:
        physical_fields = get_physical_anomaly_fields(
            s=s,
            fields=physical_fields,
            clim_time_range=CLIM_TIME_RANGE,
            clim_period=CLIM_PERIOD,
            clim_rolling_window=CLIM_ROLLING_WINDOW,
            interpolate=INTERPOLATE,
            recalculate_climatology=False,
            build_analysis=BUILD_ANALYSIS,
        )

    leadtime_dim = physical_fields.input.earthml.guessed_dims.leadtime
    if leadtime_dim is None:
        raise ValueError("Could not determine physical leadtime dimension")

    realization_dim = "realization"

    n_per_init = int(
        physical_fields.input.sizes.get(realization_dim, 1)
    )

    if SAMPLE_WITHIN_INIT is not None and not (
        0 <= SAMPLE_WITHIN_INIT < n_per_init
    ):
        raise ValueError(
            f"SAMPLE_WITHIN_INIT={SAMPLE_WITHIN_INIT} outside "
            f"[0, {n_per_init - 1}]"
        )

    sample_indices = (
        range(n_per_init)
        if SAMPLE_WITHIN_INIT is None
        else (SAMPLE_WITHIN_INIT,)
    )

    for init_time in requested_times:
        matching = np.flatnonzero(available_times == init_time)

        if len(matching) == 0:
            print(f"WARNING: physical fields unavailable for {init_time}")
            continue

        time_index = int(matching[0])

        for sample_within_init in sample_indices:
            fields = physical_fields.isel(
                **{time_dim: time_index, leadtime_dim: 0}
            )

            # Select the same realization wherever it exists.
            fields = Fields(
                input=fields.input.isel(
                    {realization_dim: sample_within_init},
                    drop=True,
                ) if realization_dim in fields.input.dims else fields.input,

                target=fields.target.isel(
                    {realization_dim: sample_within_init},
                    drop=True,
                ) if realization_dim in fields.target.dims else fields.target,

                corrected=(
                    fields.corrected.isel(
                        {realization_dim: sample_within_init},
                        drop=True,
                    )
                    if realization_dim in fields.corrected.dims
                    else fields.corrected
                ) if fields.corrected is not None else None,
            )

            if not PHYSICAL_ANOMALIES:
                fields = Fields(
                    input=_convert_kelvin_to_celsius(
                        fields.input, var=s.var_fc
                    ),
                    target=_convert_kelvin_to_celsius(
                        fields.target, var=s.var_an
                    ),
                    corrected=(
                        _convert_kelvin_to_celsius(
                            fields.corrected, var=s.var_fc
                        )
                        if fields.corrected is not None else None
                    ),
                )

            selected_samples.append((
                time_index * n_per_init + sample_within_init,
                pd.Timestamp(init_time),
                sample_within_init,
                fields,
            ))

    return selected_samples


# ==========================================================
# Plot selected fields for one leadtime
# ==========================================================

def plot_fields(
    s: Settings,
    normalized: bool,
    leadtime: int,
    selected_samples: list[tuple[int, pd.Timestamp, int, Fields]],
) -> int:
    field_limits: dict[
        tuple[FieldName, int],
        tuple[float, float],
    ] = {}

    space = (
        f"normalized_{NORMALIZED_SOURCE}"
        if normalized
        else "physical_anomaly" if PHYSICAL_ANOMALIES
        else "physical"
    )

    for field_name in PLOT_FIELDS:
        scale = PLOT_SCALES[
            "normalized" if normalized else "physical"
        ][field_name]

        channel_arrays: dict[int, list[xr.DataArray]] = {}

        # Collect fields across all samples, grouped by channel
        for _, _, _, fields in selected_samples:
            field = fields.get(field_name)

            if field is None:
                continue

            for channel, channel_field in _select_plot_channels(
                field,
                field_name,
            ).items():
                channel_arrays.setdefault(channel, []).append(
                    subset_spatially(channel_field)
                )

        # Calculate common limits across samples for each channel
        for channel, arrays in channel_arrays.items():
            field_limits[field_name, channel] = _get_plot_limits(
                arrays,
                scale=scale,
            )

    saved = 0

    output_dir = (
        OUTPUT_ROOT
        / s.output_name
        / "plots"
        / "maps"
        / "fields"
        / space
        / f"leadtime_{leadtime}"
    )

    for (
        sample_index,
        init_time,
        sample_within_init,
        fields,
    ) in selected_samples:

        time_label = init_time.strftime("%Y%m%dT%H%M")
        time_title = init_time.strftime(PLOT_TITLE_STRFTIME)

        for field_name in PLOT_FIELDS:
            field = fields.get(field_name)

            if field is None:
                continue

            for channel, channel_field in _select_plot_channels(
                field,
                field_name,
            ).items():
                channel_field = subset_spatially(channel_field)

                # --------------------------------------------------
                # Output path
                # --------------------------------------------------

                output_field_dir = (
                    output_dir
                    / field_name
                )

                output_field_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                filename = (
                    f"init_{time_label}"
                    f"_channel_{channel}"
                    f"_sample_{sample_within_init}"
                    f"_leadtime_{leadtime}.png"
                )

                out_file = output_field_dir / filename

                if out_file.exists() and not REGENERATE_PLOTS:
                    continue

                # --------------------------------------------------
                # Plot metadata
                # --------------------------------------------------

                title = (
                    f"{field_name.replace('_', ' ').title()}\n"
                    f"Channel: {channel} · "
                    f"Init: {time_title} · "
                    f"Leadtime: {leadtime} {s.leadtime_unit}"
                )

                lat_dim = channel_field.earthml.guessed_dims.latitude
                lon_dim = channel_field.earthml.guessed_dims.longitude

                if lat_dim is None or lon_dim is None:
                    raise ValueError(
                        f"Could not determine spatial dimensions "
                        f"for {field_name}, channel={channel}"
                    )

                # --------------------------------------------------
                # Plot
                # --------------------------------------------------

                scale = PLOT_SCALES[
                    "normalized" if normalized else "physical"
                ][field_name]

                vmin, vmax = field_limits[field_name, channel]

                plot_field_map(
                    channel_field,
                    var=s.var_an,
                    title=title,
                    out_file=out_file,
                    cmap=(
                        PLOT_CMAP_CENTERED
                        if scale["centered"]
                        else PLOT_CMAP
                    ),
                    centered=scale["centered"],
                    vmin=vmin,
                    vmax=vmax,
                    levels=PLOT_LEVELS,
                    plot_type=PLOT_TYPE,
                    figsize=PLOT_FIGSIZE,
                    spatial_dims=(lat_dim, lon_dim),
                    regions=None,
                    plot_title=PLOT_TITLE,
                    plot_labels=PLOT_LABELS,
                    title_size=TITLE_SIZE,
                    label_size=LABEL_SIZE,
                    tick_size=TICK_SIZE,
                    dpi=DPI,
                )

                saved += 1

    return saved


def plot_aggregated(
    s: Settings,
    normalized: bool,
    leadtime: int,
    selected_samples: list[tuple[int, pd.Timestamp, int, Fields]],
) -> int:
    if not selected_samples:
        return 0

    # ----------------------------------------------------------
    # Aggregate fields
    # ----------------------------------------------------------

    samples = [
        fields
        for _, _, _, fields in selected_samples
    ]

    space = (
        f"normalized_{NORMALIZED_SOURCE}"
        if normalized
        else "physical_anomaly" if PHYSICAL_ANOMALIES
        else "physical"
    )

    init_times = [
        pd.Timestamp(init_time)
        for _, init_time, _, _ in selected_samples
    ]

    first_init = min(init_times).strftime("%Y%m%dT%H%M")
    last_init = max(init_times).strftime("%Y%m%dT%H%M")

    output_dir = (
        OUTPUT_ROOT
        / s.output_name
        / "plots"
        / "maps"
        / "fields"
        / space
        / f"leadtime_{leadtime}"
        / "aggregated"
        / f"{first_init}_{last_init}"
    )

    saved = 0

    for field_name in AGGREGATED_FIELDS:

        # ------------------------------------------------------
        # Calculate aggregated field
        # ------------------------------------------------------

        field = getattr(Fields, field_name)(samples)

        if field is None:
            continue

        scale = PLOT_SCALES[
            "normalized" if normalized else "physical"
        ][field_name]

        for channel, channel_field in _select_plot_channels(
            field,
            field_name,
        ).items():
            channel_field = subset_spatially(channel_field)

            # --------------------------------------------------
            # Output path
            # --------------------------------------------------
            output_field_dir = (
                output_dir
                / field_name
            )

            output_field_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            out_file = (
                output_field_dir
                / (
                    f"channel_{channel}"
                    f"_leadtime_{leadtime}.png"
                )
            )

            if out_file.exists() and not REGENERATE_PLOTS:
                continue

            # --------------------------------------------------
            # Plot metadata
            # --------------------------------------------------

            title = (
                f"{field_name.replace('_', ' ').title()}\n"
                f"Channel: {channel} · "
                f"Leadtime: {leadtime} {s.leadtime_unit} · "
                f"Samples: {len(samples)}"
            )

            lat_dim = channel_field.earthml.guessed_dims.latitude
            lon_dim = channel_field.earthml.guessed_dims.longitude

            if lat_dim is None or lon_dim is None:
                raise ValueError(
                    f"Could not determine spatial dimensions "
                    f"for {field_name}, channel={channel}"
                )

            # --------------------------------------------------
            # Color scaling
            # --------------------------------------------------

            vmin, vmax = _get_plot_limits(
                [channel_field],
                scale=scale,
            )

            # --------------------------------------------------
            # Plot
            # --------------------------------------------------

            plot_field_map(
                channel_field,
                var=s.var_an,
                title=title,
                out_file=out_file,
                cmap=(
                    PLOT_CMAP_CENTERED
                    if scale["centered"]
                    else PLOT_CMAP
                ),
                centered=scale["centered"],
                vmin=vmin,
                vmax=vmax,
                levels=PLOT_LEVELS,
                plot_type=PLOT_TYPE,
                figsize=PLOT_FIGSIZE,
                spatial_dims=(lat_dim, lon_dim),
                regions=None,
                plot_title=PLOT_TITLE,
                plot_labels=PLOT_LABELS,
                title_size=TITLE_SIZE,
                label_size=LABEL_SIZE,
                tick_size=TICK_SIZE,
                dpi=DPI,
            )

            saved += 1

    return saved


if __name__ == "__main__":
    main()
