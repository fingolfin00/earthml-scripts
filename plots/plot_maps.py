from pathlib import Path
from typing import Literal, TypedDict

from selection import (
    configure_matplotlib,
    get_selection,
)

configure_matplotlib()

import numpy as np
import pandas as pd
import xarray as xr
from earthml import (
    AggFieldName,
    ClimPeriod,
    FieldName,
    Fields,
    Settings,
    TimeRangeSplit,
    get_normalized_dataset,
    get_normalized_fields,
    get_physical_anomaly_fields,
    get_physical_fields,
    kelvin_to_celsius,
    select_time_range,
)
from earthml.base.fields import get_physical_climatological_baseline
from earthml.plots import (
    VARIABLE_UNITS,
    plot_field_map,
)
from metrics import (
    ClimatologyAlignment,
    get_climatology_label,
    get_climatology_times,
)

# ==========================================================
# Definitions
# ==========================================================

class ColorScale(TypedDict):
    vmin: float | None
    vmax: float | None
    quantile: float
    centered: bool


SelectedSample = tuple[int, pd.Timestamp, int, Fields]
SampleGroups = dict[str, list[SelectedSample]]
PlotGroups = dict[str, tuple[list[SelectedSample], tuple[FieldName, ...]]]
FieldLimitKey = tuple[str, FieldName, int, pd.Timestamp | None, int | None]

# ==========================================================
# Configuration
# ==========================================================

REGENERATE_PLOTS = True
BUILD_ANALYSIS = True
INTERPOLATE: bool | None = None

NORMALIZED = True

NORMALIZED_SOURCE: Literal[
    "saved",
    "reconstructed",
    "auto",
] = "reconstructed"

# Always compare the original and climatologically corrected forecasts.
# In normalized mode zero correction duplicates one of these.
# In physical member mode it may differ when the NN reconstructs from an ensemble mean.
PLOT_ZERO_CORRECTION_BASELINE = True
PLOT_CLIMATOLOGICAL_DECOMPOSITION = True

# Normalized input channels are not necessarily in target space.
# Explicitly opt in only for comparable input/target channels.
# Mapping: input channel -> target channel.
NORMALIZED_SHARED_INPUT_CHANNELS: dict[int, int] = {}
# NORMALIZED_SHARED_INPUT_CHANNELS = {0: 0}

# Require the original fitted normalizers by default.
ALLOW_NORMALIZER_REFIT = False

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
    "squared_error_improvement",    # (mlfc - an)^2 - (baseline - an)^2 (negative sign means improvement)
)

AGGREGATED_FIELDS: tuple[AggFieldName, ...] = (
    # "mean_absolute_correction",
    # "mean_absolute_positive_correction",
    # "mean_absolute_negative_correction",
)

PHYSICAL_ANOMALIES = False
PHYSICAL_REALIZATION_MODE: Literal["member", "mean"] = "member"

CLIM_TIME_RANGE: TimeRangeSplit | tuple[str, str] = "train"
# CLIM_TIME_RANGE = "train_val"

CLIMATOLOGY_ALIGNMENT: ClimatologyAlignment = "common"
# CLIMATOLOGY_ALIGNMENT = "experiment"
# CLIMATOLOGY_ALIGNMENT = "strict"

CLIM_PERIOD: ClimPeriod | None = ClimPeriod.MONTH
# CLIM_PERIOD = None
# CLIM_PERIOD = ClimPeriod.HOUR

CLIM_ROLLING_WINDOW: int | None = None

# ----------------------------------------------------------
# Leadtime selection
# ----------------------------------------------------------

LEADTIMES: list[int] | None = [36]
# LEADTIMES: list[int] | None = [6]
# LEADTIMES: list[int] | None = None # all experiment leadtimes

# ----------------------------------------------------------
# Time selection
# ----------------------------------------------------------

TIME_SPLIT: TimeRangeSplit = "test"
# "train", "val", "test", "train_val", "full"

INFERENCE_PERIOD: TimeRangeSplit | tuple[str, str] | None = None
# None -> default split stores; otherwise use inference/<start>_<end>/test_{corrected,normalized}.zarr
# INFERENCE_PERIOD = ("2025-01-01", "2025-05-12")
# INFERENCE_PERIOD = ("2025-01-01T00:00:00", "2025-01-01T00:00:00")

# Initialization times to plot. None -> all times in the selected split.
WANTED_TIMES: list[str] | None = [
    "2025-04-08T12:00:00", # B12 residual 36h sample norm
    "2025-02-03T12:00:00", # B14 residual 36h sample norm
    "2025-03-30T12:00:00", # W3  residual 36h sample norm
    "2025-02-12T12:00:00", # W4  residual 36h sample norm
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

# Optional spatial subset applied only for plotting.
LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None

# Central degradation box
# LAT_RANGE = (30, 45)
# LON_RANGE = (-108, -90)

# ----------------------------------------------------------
# Plot appearance
# ----------------------------------------------------------

PLOT_TYPE: Literal["pcolormesh", "contourf"] = "pcolormesh"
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

SHARED_BASELINE_SCALES = True
SHARED_FULL_FIELD_SCALES = True
COLOR_SCALE_SCOPE: Literal["sample", "time", "global"] = "global"

PLOT_SCALES: dict[
    Literal["normalized", "physical"],
    dict[FieldName | AggFieldName, ColorScale],
] = {
    "normalized": {
        "input": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "baseline": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "target": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "corrected": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "input_error": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "corrected_error": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "ideal_correction": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "correction": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "input_squared_error": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "corrected_squared_error": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "squared_error_improvement": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "mean_absolute_correction": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_positive_correction": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_negative_correction": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
    },
    "physical": {
        "input": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=False),
        "baseline": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=False),
        "target": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=False),
        "corrected": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=False),
        "input_error": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "corrected_error": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "ideal_correction": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "correction": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "input_squared_error": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "corrected_squared_error": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "squared_error_improvement": ColorScale(vmin=None, vmax=None, quantile=0.99, centered=True),
        "mean_absolute_correction": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_positive_correction": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
        "mean_absolute_negative_correction": ColorScale(vmin=0.0, vmax=None, quantile=0.99, centered=False),
    },
}

PLOT_TITLE_STRFTIME = "%d.%m.%Y %H:%M"

# ==========================================================
# Sample selection
# ==========================================================

def get_selected_samples(
    s: Settings,
    normalized: bool,
    leadtime: int,
    *,
    climatology_times: pd.DatetimeIndex | None = None,
) -> SampleGroups:
    interpolate = (
        s.interpolate_analysis
        if INTERPOLATE is None
        else INTERPOLATE
    )

    requested_times = (
        None
        if WANTED_TIMES is None
        else pd.DatetimeIndex(
            pd.to_datetime(WANTED_TIMES)
        ).unique().sort_values()
    )

    if requested_times is not None and requested_times.empty:
        return {}

    if normalized:
        return get_normalized_samples(
            s=s,
            leadtime=leadtime,
            requested_times=requested_times,
            interpolate=interpolate,
        )

    return get_physical_samples(
        s=s,
        leadtime=leadtime,
        requested_times=requested_times,
        interpolate=interpolate,
        climatology_times=climatology_times,
    )

# ==========================================================
# Normalized fields
# ==========================================================

def get_normalized_samples(
    s: Settings,
    leadtime: int,
    requested_times: pd.DatetimeIndex | None,
    interpolate: bool,
) -> SampleGroups:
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

    # ----------------------------------------------------------
    # Reference groups
    # ----------------------------------------------------------

    baseline_groups = {
        "vs_original": "baseline",
        "vs_climatological": "baseline_climatological",
    }

    if PLOT_ZERO_CORRECTION_BASELINE:
        baseline_groups["vs_zero_correction"] = "baseline_zero_correction"
    else:
        zero_group = (
            "vs_climatological"
            if s.target_mode in {
                "anomaly", "anomaly_residual", "anomaly_residual_realization",
            }
            else "vs_original"
        )
        print(f"Zero-correction baseline is represented by {zero_group}")

    sample_groups: SampleGroups = {
        "common": [],
        **{name: [] for name in baseline_groups},
    }
    if PLOT_CLIMATOLOGICAL_DECOMPOSITION:
        sample_groups["decomposition"] = []

    # ----------------------------------------------------------
    # Load and select normalized samples
    # ----------------------------------------------------------

    for split in selected_splits:
        ds = get_normalized_dataset(
            s=s,
            split=split,
            leadtime=leadtime,
            inference_period=INFERENCE_PERIOD,
            neural_member=NEURAL_MEMBER,
            source=NORMALIZED_SOURCE,
            interpolate_analysis=interpolate,
            allow_refit=ALLOW_NORMALIZER_REFIT,
        )

        if "neural_member" in ds.dims:
            raise ValueError(
                "Select NEURAL_MEMBER explicitly when plotting normalized neural ensemble fields"
            )

        missing = set(baseline_groups.values()) - set(ds.data_vars)
        if missing:
            raise ValueError(
                f"Missing baselines {sorted(missing)} for "
                f"{s.output_name}, split={split}. "
                "Use NORMALIZED_SOURCE='reconstructed' for older stores."
            )

        available_times = pd.DatetimeIndex(ds.time.values)

        times = (
            available_times
            if requested_times is None
            else requested_times[requested_times.isin(available_times)]
        )

        n_per_init = int(ds.sizes.get("sample_within_init", 1))
        if SAMPLE_WITHIN_INIT is not None and not (
            0 <= SAMPLE_WITHIN_INIT < n_per_init
        ):
            raise ValueError(
                f"SAMPLE_WITHIN_INIT={SAMPLE_WITHIN_INIT} outside "
                f"[0, {n_per_init - 1}] for {split}"
            )

        sample_indices = (
            range(n_per_init)
            if SAMPLE_WITHIN_INIT is None
            else (SAMPLE_WITHIN_INIT,)
        )

        for init_time in times:
            time_index = int(available_times.get_loc(init_time))

            for sample_within_init in sample_indices:
                key = (
                    time_index * n_per_init + sample_within_init,
                    pd.Timestamp(init_time),
                    sample_within_init,
                )

                references = {}
                for group, baseline_name in baseline_groups.items():
                    fields = get_normalized_fields(
                        ds=ds,
                        init_time=pd.Timestamp(init_time),
                        sample_within_init=sample_within_init,
                        apply_masks=True,
                        baseline=baseline_name,
                    )
                    references[group] = fields
                    sample_groups[group].append((*key, fields))

                original = references["vs_original"]
                climatological = references["vs_climatological"]

                sample_groups["common"].append((*key, original))

                if PLOT_CLIMATOLOGICAL_DECOMPOSITION:
                    # Treat the climatologically corrected forecast as the
                    # corrected field, relative to the original forecast.
                    clim_fields = Fields(
                        input=original.input,
                        target=original.target,
                        baseline=original.reference_baseline,
                        corrected=climatological.reference_baseline,
                    )
                    sample_groups["decomposition"].append(
                        (*key, clim_fields)
                    )

    return sample_groups

# ==========================================================
# Physical fields
# ==========================================================

def get_physical_samples(
    s: Settings,
    leadtime: int,
    requested_times: pd.DatetimeIndex | None,
    interpolate: bool,
    *,
    climatology_times: pd.DatetimeIndex | None = None,
) -> SampleGroups:
    # ----------------------------------------------------------
    # Load physical fields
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
        interpolate=interpolate,
        build_analysis=BUILD_ANALYSIS,
    )

    if PHYSICAL_REALIZATION_MODE not in {"member", "mean"}:
        raise ValueError(f"Invalid {PHYSICAL_REALIZATION_MODE=}")

    time_dim = physical_fields.input.earthml.guessed_dims.time
    leadtime_dim = physical_fields.input.earthml.guessed_dims.leadtime
    if time_dim is None or leadtime_dim is None:
        raise ValueError("Could not determine physical time/leadtime dimensions")

    available_times = pd.DatetimeIndex(physical_fields.input[time_dim].values)
    if available_times.empty:
        return {}

    if requested_times is None:
        requested_times = available_times.unique().sort_values()

    clim_period = (
        s.clim_period
        if CLIM_PERIOD is None
        else CLIM_PERIOD
    )

    # ----------------------------------------------------------
    # Reference fields
    # ----------------------------------------------------------

    sample_groups: SampleGroups
    climatological: xr.DataArray | None = None
    zero_reference: xr.DataArray | None = None

    if PHYSICAL_ANOMALIES:
        # Preserve the existing model-specific anomaly diagnostic
        physical_fields = get_physical_anomaly_fields(
            s=s,
            fields=physical_fields,
            clim_time_range=CLIM_TIME_RANGE,
            clim_period=clim_period,
            clim_rolling_window=CLIM_ROLLING_WINDOW,
            interpolate=interpolate,
            recalculate_climatology=False,
            build_analysis=BUILD_ANALYSIS,
            climatology_times=climatology_times,
        )

        sample_groups = {"physical": []}

    else:
        climatological = get_physical_climatological_baseline(
            s=s,
            fields=physical_fields,
            clim_time_range=CLIM_TIME_RANGE,
            clim_period=clim_period,
            clim_rolling_window=CLIM_ROLLING_WINDOW,
            interpolate=interpolate,
            recalculate_climatology=False,
            build_analysis=BUILD_ANALYSIS,
            climatology_times=climatology_times,
        )

        sample_groups = {
            "common": [],
            "vs_original": [],
            "vs_climatological": [],
        }

        if PLOT_CLIMATOLOGICAL_DECOMPOSITION:
            sample_groups["decomposition"] = []

        if PLOT_ZERO_CORRECTION_BASELINE:

            anomaly_mode = s.target_mode in {
                "anomaly",
                "anomaly_residual",
                "anomaly_residual_realization",
            }

            # ----------------------------------------------------------
            # Training-space zero-correction reference
            # ----------------------------------------------------------

            if anomaly_mode:

                if (
                    CLIM_TIME_RANGE == "train"
                    and clim_period == s.clim_period
                    and CLIM_ROLLING_WINDOW is None
                    and climatology_times is None
                ):
                    zero_reference = climatological

                else:
                    zero_reference = get_physical_climatological_baseline(
                        s=s,
                        fields=physical_fields,
                        clim_time_range="train",
                        clim_period=s.clim_period,
                        clim_rolling_window=None,
                        interpolate=interpolate,
                        recalculate_climatology=False,
                        build_analysis=BUILD_ANALYSIS,
                    )

            else:
                zero_reference = physical_fields.input

            # Deterministic residual targets reconstruct around the ensemble
            # mean even when the network predicts from individual members.
            if (
                s.target_mode in {"residual", "anomaly_residual"}
                or s.input_realization_avg
                or (
                    physical_fields.corrected is not None
                    and physical_fields.corrected.sizes.get(
                        "realization", 1
                    ) == 1
                )
            ) and "realization" in zero_reference.dims:

                zero_reference = zero_reference.mean(
                    "realization",
                    skipna=True,
                    keep_attrs=True,
                )

            sample_groups["vs_zero_correction"] = []

    # ----------------------------------------------------------
    # Realization selection
    # ----------------------------------------------------------

    realization_dim = "realization"
    n_per_init = int(physical_fields.input.sizes.get(realization_dim, 1))

    if PHYSICAL_REALIZATION_MODE == "mean":
        # SAMPLE_WITHIN_INIT is deliberately ignored in ensemble-mean mode
        sample_indices = (0,)
        print("Physical realization mode: ensemble mean")
    else:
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

        if (
            n_per_init > 1
            and physical_fields.corrected is not None
            and physical_fields.corrected.sizes.get(realization_dim, 1) == 1
        ):
            print(
                "WARNING: comparing individual forecast members with a "
                "deterministic MLFC. Use PHYSICAL_REALIZATION_MODE='mean' "
                "for ensemble-mean skill comparisons."
            )

    def select_physical(
        da: xr.DataArray | None,
        init_time: pd.Timestamp,
        sample_within_init: int,
    ) -> xr.DataArray | None:
        if da is None:
            return None

        if "neural_member" in da.dims:
            if NEURAL_MEMBER is None:
                raise ValueError("Select NEURAL_MEMBER explicitly for physical fields")
            da = da.sel(neural_member=NEURAL_MEMBER, drop=True)

        # Select by coordinates, not by offsets into potentially different time axes
        indexers = {
            dim: value
            for dim, value in ((time_dim, init_time), (leadtime_dim, leadtime))
            if dim in da.dims
        }
        da = da.sel(indexers, drop=True)

        if realization_dim in da.dims:
            if PHYSICAL_REALIZATION_MODE == "mean":
                da = da.mean(realization_dim, skipna=True, keep_attrs=True)
            elif da.sizes[realization_dim] == 1:
                da = da.isel({realization_dim: 0}, drop=True)
            elif realization_dim in physical_fields.input.dims:
                member = physical_fields.input[realization_dim].values[sample_within_init]
                da = da.sel({realization_dim: member}, drop=True)
            else:
                raise ValueError("Cannot match forecast and corrected realization coordinates")

        return da

    # ----------------------------------------------------------
    # Select and assemble physical samples
    # ----------------------------------------------------------

    for init_time in requested_times:
        matching = np.flatnonzero(available_times == init_time)
        if len(matching) == 0:
            print(f"WARNING: physical fields unavailable for {init_time}")
            continue
        time_index = int(matching[0])

        # Skip missing predictions/analysis rather than pairing different dates.
        if any(
            da is not None and time_dim in da.dims
            and init_time not in pd.DatetimeIndex(da[time_dim].values)
            for da in (physical_fields.target, physical_fields.corrected)
        ):
            print(f"WARNING: target or corrected field unavailable for {init_time}")
            continue

        for sample_within_init in sample_indices:
            key = (
                time_index * (1 if PHYSICAL_REALIZATION_MODE == "mean" else n_per_init)
                + sample_within_init,
                pd.Timestamp(init_time),
                sample_within_init,
            )
            fc = select_physical(physical_fields.input, init_time, sample_within_init)
            an = select_physical(physical_fields.target, init_time, sample_within_init)
            mlfc = select_physical(physical_fields.corrected, init_time, sample_within_init)

            if fc is None or an is None:
                raise ValueError("Physical forecast and analysis fields are required")

            if PHYSICAL_ANOMALIES:
                sample_groups["physical"].append((*key, Fields(
                    input=fc, target=an, corrected=mlfc,
                )))
                continue

            clim = select_physical(climatological, init_time, sample_within_init)
            zero = select_physical(zero_reference, init_time, sample_within_init)

            if clim is None:
                raise ValueError("Physical climatological baseline is required")

            # Convert absolute temperatures before forming differences.
            fc = kelvin_to_celsius(
                fc,
                default_unit=VARIABLE_UNITS.get(s.var_fc, ""),
            )
            an = kelvin_to_celsius(
                an,
                default_unit=VARIABLE_UNITS.get(s.var_an, ""),
            )
            clim = kelvin_to_celsius(
                clim,
                default_unit=VARIABLE_UNITS.get(s.var_fc, ""),
            )
            if mlfc is not None:
                mlfc = kelvin_to_celsius(
                    mlfc,
                    default_unit=VARIABLE_UNITS.get(s.var_fc, ""),
                )
            if zero is not None:
                zero = kelvin_to_celsius(
                    zero,
                    default_unit=VARIABLE_UNITS.get(s.var_fc, ""),
                )

            # Require the same grid and evaluate all references on common support.
            arrays = {"fc": fc, "an": an, "clim": clim}
            if mlfc is not None:
                arrays["mlfc"] = mlfc
            if zero is not None:
                arrays["zero"] = zero
            for name, da in arrays.items():
                if set(da.dims) != set(fc.dims):
                    raise ValueError(
                        f"Physical {name} dimensions {da.dims} differ "
                        f"from forecast dimensions {fc.dims}"
                    )
            arrays = dict(zip(
                arrays,
                xr.align(*arrays.values(), join="exact"),
                strict=True,
            ))
            valid = np.isfinite(arrays["fc"])
            for da in arrays.values():
                valid = valid & np.isfinite(da)
            arrays = {name: da.where(valid) for name, da in arrays.items()}
            fc, an, clim = arrays["fc"], arrays["an"], arrays["clim"]
            mlfc, zero = arrays.get("mlfc"), arrays.get("zero")

            original = Fields(input=fc, target=an, corrected=mlfc, baseline=fc)
            clim_fields = Fields(input=fc, target=an, corrected=mlfc, baseline=clim)
            sample_groups["common"].append((*key, original))
            sample_groups["vs_original"].append((*key, original))
            sample_groups["vs_climatological"].append((*key, clim_fields))

            if PLOT_ZERO_CORRECTION_BASELINE:
                sample_groups["vs_zero_correction"].append((*key, Fields(
                    input=fc, target=an, corrected=mlfc, baseline=zero,
                )))

            if PLOT_CLIMATOLOGICAL_DECOMPOSITION:
                sample_groups["decomposition"].append((*key, Fields(
                    input=fc, target=an, corrected=clim, baseline=fc,
                )))

    return sample_groups

# ==========================================================
# Channel and spatial selection
# ==========================================================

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


def subset_spatially(field: xr.DataArray) -> xr.DataArray:
    """Apply optional latitude/longitude plotting subset."""
    lat_dim = field.earthml.guessed_dims.latitude
    lon_dim = field.earthml.guessed_dims.longitude

    if lat_dim is None or lon_dim is None:
        raise ValueError("Could not determine spatial dimensions of field.")

    if LAT_RANGE is not None:
        field = field.sel({lat_dim: _coord_slice(field[lat_dim], LAT_RANGE)})

    if LON_RANGE is not None:
        field = field.sel({lon_dim: _coord_slice(field[lon_dim], LON_RANGE)})

    return field

# ==========================================================
# Color scales
# ==========================================================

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


def _field_limit_key(
    normalized: bool,
    group: str,
    field_name: FieldName,
    channel: int,
    init_time: pd.Timestamp,
    sample_within_init: int,
) -> FieldLimitKey:
    """Identify the fields and samples that share one color scale."""
    scale_group = "" if SHARED_BASELINE_SCALES else group
    scale_field = field_name
    scale_channel = channel

    if SHARED_FULL_FIELD_SCALES:
        if field_name in {"baseline", "target", "corrected"}:
            scale_group = ""
            scale_field = "target"

        elif field_name == "input":
            if not normalized:
                scale_group = ""
                scale_field = "target"
            elif channel in NORMALIZED_SHARED_INPUT_CHANNELS:
                scale_group = ""
                scale_field = "target"
                scale_channel = NORMALIZED_SHARED_INPUT_CHANNELS[channel]

    if COLOR_SCALE_SCOPE == "global":
        return scale_group, scale_field, scale_channel, None, None
    if COLOR_SCALE_SCOPE == "time":
        return scale_group, scale_field, scale_channel, init_time, None
    if COLOR_SCALE_SCOPE == "sample":
        return scale_group, scale_field, scale_channel, init_time, sample_within_init

    raise ValueError(f"Invalid {COLOR_SCALE_SCOPE=}")


def collect_field_limits(
    normalized: bool,
    groups: PlotGroups,
) -> dict[FieldLimitKey, tuple[float, float]]:
    """Pool values according to the configured field and temporal scope."""
    field_arrays: dict[FieldLimitKey, list[xr.DataArray]] = {}

    for group, (samples, plot_names) in groups.items():
        for field_name in plot_names:
            for _, init_time, sample_within_init, fields in samples:
                field = fields.get(field_name)
                if field is None:
                    continue

                for channel, channel_field in _select_plot_channels(
                    field, field_name,
                ).items():
                    key = _field_limit_key(
                        normalized, group, field_name, channel,
                        init_time, sample_within_init,
                    )
                    field_arrays.setdefault(key, []).append(
                        subset_spatially(channel_field)
                    )

    scales = PLOT_SCALES["normalized" if normalized else "physical"]
    return {
        key: _get_plot_limits(arrays, scale=scales[key[1]])
        for key, arrays in field_arrays.items()
    }

# ==========================================================
# Plotting helpers
# ==========================================================

def get_field_map_dir(
    s: Settings,
    *,
    normalized: bool,
    leadtime: int,
    group: str,
    climatology_times: pd.DatetimeIndex | None = None,
) -> Path:
    if normalized:
        space = f"normalized_{NORMALIZED_SOURCE}"

    elif PHYSICAL_ANOMALIES:
        space = f"physical_anomaly_{PHYSICAL_REALIZATION_MODE}"

    else:
        space = f"physical_{PHYSICAL_REALIZATION_MODE}"

    output_dir = (
        s.plot_dir
        / "maps"
        / "fields"
        / space
        / f"leadtime_{leadtime}"
    )

    if not normalized:

        output_dir /= get_climatology_label(
            time_range=select_time_range(s, CLIM_TIME_RANGE),
            clim_period=(
                s.clim_period
                if CLIM_PERIOD is None
                else CLIM_PERIOD
            ),
            rolling_window=CLIM_ROLLING_WINDOW,
            climatology_times=climatology_times,
        )

    if group != "physical":
        output_dir /= group

    return output_dir


def render_field_map(
    field: xr.DataArray,
    *,
    var: str,
    title: str,
    out_file: Path,
    scale: ColorScale,
    vmin: float,
    vmax: float,
) -> None:
    lat_dim = field.earthml.guessed_dims.latitude
    lon_dim = field.earthml.guessed_dims.longitude

    if lat_dim is None or lon_dim is None:
        raise ValueError(
            f"Could not determine spatial dimensions: {field.dims}"
        )

    plot_field_map(
        field,
        var=var,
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

# ==========================================================
# Plot individual fields
# ==========================================================

def plot_fields(
    s: Settings,
    normalized: bool,
    leadtime: int,
    selected_samples: list[SelectedSample],
    group: str,
    plot_names: tuple[FieldName, ...],
    shared_limits: dict[FieldLimitKey, tuple[float, float]],
    aliases: dict[str, str] | None = None,
    *,
    climatology_times: pd.DatetimeIndex | None = None,
) -> int:
    aliases = aliases or {}
    scales = PLOT_SCALES["normalized" if normalized else "physical"]

    output_dir = get_field_map_dir(
        s=s,
        normalized=normalized,
        leadtime=leadtime,
        group=group,
        climatology_times=climatology_times,
    )

    saved = 0

    for _, init_time, sample_within_init, fields in selected_samples:
        time_label = init_time.strftime("%Y%m%dT%H%M")
        time_title = init_time.strftime(PLOT_TITLE_STRFTIME)

        for field_name in plot_names:
            field = fields.get(field_name)

            if field is None:
                continue

            for channel, channel_field in _select_plot_channels(
                field,
                field_name,
            ).items():
                channel_field = subset_spatially(channel_field)

                # ----------------------------------------------------------
                # Output path
                # ----------------------------------------------------------

                output_name = aliases.get(field_name, field_name)
                output_field_dir = output_dir / output_name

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

                # ----------------------------------------------------------
                # Plot metadata and color scale
                # ----------------------------------------------------------

                title = (
                    f"{output_name.replace('_', ' ').title()}"
                    + (
                        f" ({group.replace('_', ' ')})"
                        if group.startswith("vs_")
                        else ""
                    )
                    + "\n"
                    f"Channel: {channel} · "
                    f"Init: {time_title} · "
                    f"Leadtime: {leadtime} {s.leadtime_unit}"
                )

                scale_key = _field_limit_key(
                    normalized, group, field_name, channel,
                    init_time, sample_within_init,
                )
                scale = scales[scale_key[1]]
                vmin, vmax = shared_limits[scale_key]

                # ----------------------------------------------------------
                # Plot
                # ----------------------------------------------------------

                render_field_map(
                    channel_field,
                    var=s.var_an,
                    title=title,
                    out_file=out_file,
                    scale=scale,
                    vmin=vmin,
                    vmax=vmax,
                )

                saved += 1

    return saved

# ==========================================================
# Plot aggregated fields
# ==========================================================

def plot_aggregated(
    s: Settings,
    normalized: bool,
    leadtime: int,
    selected_samples: list[SelectedSample],
    group: str,
    *,
    climatology_times: pd.DatetimeIndex | None = None,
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
    scales = PLOT_SCALES["normalized" if normalized else "physical"]

    init_times = [
        pd.Timestamp(init_time)
        for _, init_time, _, _ in selected_samples
    ]

    first_init = min(init_times).strftime("%Y%m%dT%H%M")
    last_init = max(init_times).strftime("%Y%m%dT%H%M")

    output_dir = (
        get_field_map_dir(
            s=s,
            normalized=normalized,
            leadtime=leadtime,
            group=group,
            climatology_times=climatology_times,
        )
        / "aggregated"
        / f"{first_init}_{last_init}"
    )

    saved = 0

    for field_name in AGGREGATED_FIELDS:
        field = getattr(Fields, field_name)(samples)

        if field is None:
            continue

        scale = scales[field_name]

        for channel, channel_field in _select_plot_channels(
            field,
            field_name,
        ).items():
            channel_field = subset_spatially(channel_field)

            # ----------------------------------------------------------
            # Output path
            # ----------------------------------------------------------

            output_field_dir = output_dir / field_name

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

            # ----------------------------------------------------------
            # Plot metadata and color scale
            # ----------------------------------------------------------

            title = (
                f"{field_name.replace('_', ' ').title()}"
                + (
                    f" ({group.replace('_', ' ')})"
                    if group.startswith("vs_") else ""
                )
                + "\n"
                f"Channel: {channel} · "
                f"Leadtime: {leadtime} {s.leadtime_unit} · "
                f"Samples: {len(samples)}"
            )

            vmin, vmax = _get_plot_limits(
                [channel_field],
                scale=scale,
            )

            # ----------------------------------------------------------
            # Plot
            # ----------------------------------------------------------

            render_field_map(
                channel_field,
                var=s.var_an,
                title=title,
                out_file=out_file,
                scale=scale,
                vmin=vmin,
                vmax=vmax,
            )

            saved += 1

    return saved

# ==========================================================
# Plot orchestration
# ==========================================================

def get_plot_groups(sample_groups: SampleGroups) -> PlotGroups:
    """Assign requested fields to their appropriate reference groups."""
    common_fields: tuple[FieldName, ...] = (
        "input",
        "target",
        "corrected",
        "corrected_error",
        "corrected_squared_error",
    )

    baseline_fields: tuple[FieldName, ...] = (
        "baseline",
        "input_error",
        "ideal_correction",
        "correction",
        "input_squared_error",
        "squared_error_improvement",
    )

    groups: PlotGroups = {}

    for name, samples in sample_groups.items():
        if not samples:
            continue

        if name == "physical":
            plot_names = PLOT_FIELDS

        elif name == "common":
            plot_names = tuple(
                field
                for field in PLOT_FIELDS
                if field in common_fields
            )

        elif name == "decomposition":
            plot_names = (
                "correction",
                "squared_error_improvement",
            )

        else:
            plot_names = tuple(
                field
                for field in PLOT_FIELDS
                if field in baseline_fields
            )

        groups[name] = (samples, plot_names)

    return groups


def main() -> None:
    root, settings = get_selection()

    print(
        f"Found {len(settings)} matching "
        f"experiment(s) in {root}"
    )

    # ----------------------------------------------------------
    # Climatology timestamp selection
    # ----------------------------------------------------------

    climatology_selections = get_climatology_times(
        settings,
        time_range=CLIM_TIME_RANGE,
        alignment=(
            CLIMATOLOGY_ALIGNMENT
            if not NORMALIZED
            else "strict"
        ),
    )

    # ----------------------------------------------------------
    # Plot experiments
    # ----------------------------------------------------------

    n_saved = 0

    for s, climatology_times in zip(
        settings,
        climatology_selections,
        strict=True,
    ):

        leadtimes = (
            [int(x) for x in s.leadtimes]
            if LEADTIMES is None
            else LEADTIMES
        )

        missing_leadtimes = set(leadtimes) - {int(x) for x in s.leadtimes}

        if missing_leadtimes:
            raise ValueError(
                f"Requested leadtimes {sorted(missing_leadtimes)} are not "
                f"available for {s.output_name}. "
                f"Available leadtimes: {list(s.leadtimes)}"
            )

        for leadtime in leadtimes:
            print("=" * 80)
            print(
                f"{s.output_name}: {'normalized' if NORMALIZED else 'physical'} "
                "input/target/corrected maps, "
                f"leadtime={leadtime}"
            )

            sample_groups = get_selected_samples(
                s=s,
                normalized=NORMALIZED,
                leadtime=leadtime,
                climatology_times=climatology_times,
            )

            if not any(sample_groups.values()):
                print(
                    f"WARNING: No matching samples for "
                    f"{s.output_name}, leadtime={leadtime}"
                )
                continue

            groups = get_plot_groups(sample_groups)

            shared_limits = collect_field_limits(
                normalized=NORMALIZED,
                groups=groups,
            )

            for group, (samples, plot_names) in groups.items():
                aliases = (
                    {
                        "correction": "climatological_correction",
                        "squared_error_improvement": "climatological_improvement",
                    }
                    if group == "decomposition"
                    else {}
                )

                n_saved += plot_fields(
                    s=s,
                    normalized=NORMALIZED,
                    leadtime=leadtime,
                    selected_samples=samples,
                    group=group,
                    plot_names=plot_names,
                    shared_limits=shared_limits,
                    aliases=aliases,
                    climatology_times=climatology_times,
                )

                # Aggregate only corrections relative to a reference
                # Common fields and decomposition have no aggregate products
                if group not in {"common", "decomposition"}:
                    n_saved += plot_aggregated(
                        s=s,
                        normalized=NORMALIZED,
                        leadtime=leadtime,
                        selected_samples=samples,
                        group=group,
                        climatology_times=climatology_times,
                    )

    print(f"Done. Saved {n_saved} map(s).")


if __name__ == "__main__":
    main()
