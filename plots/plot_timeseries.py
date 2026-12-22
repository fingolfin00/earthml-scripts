from pathlib import Path
from typing import Literal

from selection import (
    configure_matplotlib,
    get_selection,
)

configure_matplotlib()

import numpy as np
import pandas as pd
import xarray as xr
from configs.locations import CITY_LOCATIONS, SEA_LOCATIONS  # noqa: F401
from earthml import (
    ClimPeriod,
    LeadtimeUnit,
    Settings,
    TimeRangeSplit,
    aggregate_leadtime_ds,
    get_and_subset_datasets,
    kelvin_to_celsius,
    select_time_range,
)
from earthml.metrics import (
    LeadtimeAgg,
    calculate_save_and_subset_climatologies,
    groupby_period,
    stack_hour_clim,
)
from earthml.plots import (
    VARIABLE_NAMES,
    VARIABLE_UNITS,
    lead_label,
    plot_field_timeseries,
    safe_label,
)
from matplotlib.path import Path as MplPath
from metrics import (
    ClimatologyAlignment,
    get_climatology_label,
    get_climatology_times,
)

# ==========================================================
# Definitions
# ==========================================================

FieldCategory = Literal["raw", "error", "absolute_error", "anomaly", "anomaly_error"]
FieldDatasets = dict[str, xr.Dataset | None]
FieldSeries = dict[str, xr.DataArray | None]

# ==========================================================
# Plot generation / representation
# ==========================================================

CATEGORY: FieldCategory = "anomaly"
PLOT_MLFC = True
INCLUDE_CLIM_FC = True
REGENERATE_PLOTS = True

# ==========================================================
# Ensemble representation
# ==========================================================

PLOT_ENS_MEAN = True
PLOT_SINGLE_MEMBERS = True
PHYSICAL_SPREAD: Literal["std", "minmax"] | None = None

NEURAL_SPREAD: Literal["std", "minmax"] | None = None
PLOT_NEURAL_MEMBERS = False

OFFSET_PLOTS = False
SERIES_OFFSETS = {
    "Forecast": 0.0,
    "Clim-corrected forecast": 2.0,
    "Corrected forecast": 4.0,
    "Analysis": 6.0,
}

# ==========================================================
# Plot settings
# ==========================================================

PLOT_TITLE = True
PLOT_LABELS = True
TITLE_SIZE = None
LABEL_SIZE = None
TICK_SIZE = None
DPI = 300

# ==========================================================
# Rolling mean
# ==========================================================

# Number of samples
ROLLING_MEAN_WINDOW: int | None = None
# ROLLING_MEAN_WINDOW = 30
ROLLING_MEAN_CENTER = True
ROLLING_MEAN_MIN_PERIODS = 1

# ==========================================================
# Data processing
# ==========================================================

INTERPOLATE: bool | None = None
BUILD_ANALYSIS = True
RECALCULATE_CLIMATOLOGY = False

# ==========================================================
# Climatology
# ==========================================================

CLIM_PERIOD: ClimPeriod | None = ClimPeriod.MONTH
# None -> use the experiment's climatological period
# CLIM_PERIOD = ClimPeriod.DAYOFYEAR_HOUR

CLIM_ROLLING_WINDOW: int | None = None
# CLIM_ROLLING_WINDOW = 31

# ==========================================================
# Time selection
# ==========================================================

TIME_RANGE: TimeRangeSplit | tuple[str, str] = (
    "test"
    # ("2025-02-01", "2025-02-28")
)

CLIM_TIME_RANGE: TimeRangeSplit | tuple[str, str] = (
    "train" # seasonal
    # "train_val" # weather
)

CLIMATOLOGY_ALIGNMENT: ClimatologyAlignment = "common"
# CLIMATOLOGY_ALIGNMENT = "experiment"
# CLIMATOLOGY_ALIGNMENT = "strict"

INFERENCE_PERIOD: TimeRangeSplit | tuple[str, str] | None = None

# ==========================================================
# Leadtime aggregation and selection
# ==========================================================

LEADTIME_AGG_MODE: LeadtimeAgg = "single"
LEADTIMES: list[int] | None = None
# LEADTIMES = [24, 48, 72]

# ==========================================================
# Spatial selection
# ==========================================================

LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None
# LAT_RANGE = (50, 25)
# LON_RANGE = (-130, -60)

# LOCATIONS = {
#     name: loc
#     for name, loc in (SEA_LOCATIONS | CITY_LOCATIONS).items()
#     if name in (
#         "newyork", "rome", "lagos", "gulfstream", "mediterranean", "nino34"
#     )
# }
# LOCATIONS = SEA_LOCATIONS
# LOCATIONS = CITY_LOCATIONS
LOCATIONS: dict[str, dict | None] = {"all": None}

# ==========================================================
# Experiment-specific selection
# ==========================================================

def resolve_data_selection(
    s: Settings,
) -> tuple[tuple[str, str], Path | None]:
    """Resolve the requested dates and optional custom inference store."""

    valid_time_range = select_time_range(s, TIME_RANGE)

    if INFERENCE_PERIOD is None:
        return valid_time_range, None

    inference_period = select_time_range(s, INFERENCE_PERIOD)

    if TIME_RANGE == "full":
        valid_time_range = inference_period

    start, end = map(pd.Timestamp, valid_time_range)
    inference_start, inference_end = map(pd.Timestamp, inference_period)

    if not inference_start <= start <= end <= inference_end:
        raise ValueError(
            f"Requested time range {valid_time_range} is not covered by "
            f"inference period {inference_period}."
        )

    mlfc_path = (
        s.exp_dir
        / "inference"
        / f"{inference_period[0]}_{inference_period[1]}"
        / "test_corrected.zarr"
    )

    if not PLOT_MLFC:
        return valid_time_range, None

    if not mlfc_path.exists():
        raise FileNotFoundError(f"Inference results not found: {mlfc_path}")

    return valid_time_range, mlfc_path


def resolve_spatial_range(
    s: Settings,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Use explicit plotting bounds or the saved experiment region."""

    region = s.region or {}

    return (
        LAT_RANGE if LAT_RANGE is not None else region.get("lat"),
        LON_RANGE if LON_RANGE is not None else region.get("lon"),
    )


def validate_leadtimes(s: Settings) -> None:
    if LEADTIMES is not None:
        if not LEADTIMES:
            raise ValueError("LEADTIMES cannot be empty. Use None for all leadtimes.")

        missing = set(LEADTIMES) - set(s.leadtimes)

        if missing:
            raise ValueError(
                f"Unavailable leadtimes {sorted(missing)} for {s.output_name}; "
                f"available: {list(s.leadtimes)}"
            )

    if LEADTIME_AGG_MODE != "single" and not s.seasonal_leadtime_windows:
        raise ValueError(
            "Seasonal leadtime aggregation requires seasonal_leadtime_windows."
        )

# ==========================================================
# Dataset loading and preparation
# ==========================================================

def ensure_corrected_leadtimes(
    ds: xr.Dataset | None,
    s: Settings,
) -> xr.Dataset | None:
    """Check explicit leadtime labels; support older positional stores."""

    if ds is None:
        return None

    dim = ds.earthml.guessed_dims.leadtime

    if dim is None:
        raise ValueError("Could not identify corrected forecast leadtime dimension.")

    expected = np.asarray(s.leadtimes)

    if dim not in ds.coords:
        if ds.sizes[dim] != len(expected):
            raise ValueError("Corrected forecast leadtime count differs from settings.")

        return ds.assign_coords({dim: expected})

    actual = np.asarray(ds[dim].values)

    # Preserve real leadtime labels and use coordinate-based selection.
    if len(actual) == len(expected) and set(actual.tolist()) == set(expected.tolist()):
        return ds.sel({dim: expected})

    # Older stores can use a zero-based positional index instead of leadtimes.
    if np.array_equal(actual, np.arange(len(expected))):
        print("WARNING: interpreting corrected forecast leadtimes as positional indices.")
        return ds.assign_coords({dim: expected})

    raise ValueError(
        f"Corrected forecast leadtimes {actual.tolist()} do not match "
        f"experiment leadtimes {expected.tolist()}."
    )


def load_fields(
    s: Settings,
    *,
    time_range: tuple[str, str],
    lat_range: tuple[float, float] | None,
    lon_range: tuple[float, float] | None,
    interpolate: bool,
    mlfc_path: Path | None,
) -> FieldDatasets:
    fc, an, mlfc = get_and_subset_datasets(
        s,
        leadtime_units=LeadtimeUnit(s.leadtime_unit),
        lat_range=lat_range,
        lon_range=lon_range,
        time_range=time_range,
        interpolate=interpolate,
        build_analysis=BUILD_ANALYSIS,
        mlfc_path=mlfc_path,
    )

    return {
        "fc": fc,
        "an": an,
        "mlfc": ensure_corrected_leadtimes(mlfc, s) if PLOT_MLFC else None,
    }


def load_climatologies(
    s: Settings,
    *,
    clim_period: ClimPeriod,
    lat_range: tuple[float, float] | None,
    lon_range: tuple[float, float] | None,
    interpolate: bool,
    include_mlfc: bool,
    climatology_times: pd.DatetimeIndex | None = None,
) -> FieldDatasets:
    fc, an, mlfc = calculate_save_and_subset_climatologies(
        s,
        leadtime_units=LeadtimeUnit(s.leadtime_unit),
        force=RECALCULATE_CLIMATOLOGY,
        clim_period=clim_period,
        rolling_window=CLIM_ROLLING_WINDOW,
        rolling_center=True,
        rolling_min_periods=1,
        lat_range=lat_range,
        lon_range=lon_range,
        time_range=select_time_range(s, CLIM_TIME_RANGE),
        interpolate=interpolate,
        engine="zarr",
        build_analysis=BUILD_ANALYSIS,
        include_mlfc=include_mlfc,
        climatology_times=climatology_times,
    )

    return {
        "fc": fc,
        "an": an,
        "mlfc": ensure_corrected_leadtimes(mlfc, s) if include_mlfc else None,
    }


def prepare_leadtimes(
    datasets: FieldDatasets,
    s: Settings,
) -> FieldDatasets:
    """Select leadtimes before aggregating, as in the original workflow."""

    result: FieldDatasets = {}

    for name, ds in datasets.items():
        if ds is None:
            result[name] = None
            continue

        leadtime_dim = ds.earthml.guessed_dims.leadtime

        if leadtime_dim is None:
            raise ValueError(f"Could not identify leadtime dimension for {name}.")

        if LEADTIMES is not None:
            ds = ds.sel({leadtime_dim: LEADTIMES})

        if LEADTIME_AGG_MODE != "single":
            ds = aggregate_leadtime_ds(
                ds=ds,
                windows=s.seasonal_leadtime_windows,
                leadtime_dim=leadtime_dim,
                leadtime_agg_coord="seasonal_leadtime",
            )

        if not ds.get_index(leadtime_dim).is_unique:
            raise ValueError(f"Non-unique leadtime coordinates for {name}.")

        result[name] = ds

    return result


def get_field_arrays(
    datasets: FieldDatasets,
    s: Settings,
) -> FieldSeries:
    """Convert absolute temperatures before forming anomalies or errors."""

    result: FieldSeries = {}

    for name, ds in datasets.items():
        var = s.var_an if name == "an" else s.var_fc

        result[name] = (
            kelvin_to_celsius(
                ds[var],
                default_unit=VARIABLE_UNITS.get(var, ""),
            )
            if ds is not None
            else None
        )

    return result


def require_field(fields: FieldSeries, name: str) -> xr.DataArray:
    da = fields.get(name)

    if da is None:
        raise ValueError(f"Required field {name!r} is unavailable.")

    return da


def calculate_anomaly(
    da: xr.DataArray,
    clim: xr.DataArray,
    *,
    time_dim: str,
    clim_period: ClimPeriod,
) -> xr.DataArray:
    da, clim = xr.unify_chunks(da, clim)
    clim = stack_hour_clim(clim, clim_period)

    return groupby_period(da, time_dim, clim_period) - clim


def prepare_category_fields(
    fields: FieldSeries,
    climatologies: FieldSeries | None,
    *,
    time_dim: str,
    clim_period: ClimPeriod,
) -> FieldSeries:
    """Build the selected diagnostic after seasonal leadtime aggregation."""

    fc = require_field(fields, "fc")
    an = require_field(fields, "an")
    mlfc = fields.get("mlfc")

    fc_clim_corrected = None

    if climatologies is not None:
        fc_anom = calculate_anomaly(
            fc,
            require_field(climatologies, "fc"),
            time_dim=time_dim,
            clim_period=clim_period,
        )

        an_anom = calculate_anomaly(
            an,
            require_field(climatologies, "an"),
            time_dim=time_dim,
            clim_period=clim_period,
        )

        if CATEGORY in {"anomaly", "anomaly_error"}:
            mlfc_clim = climatologies.get("mlfc")
            mlfc_anom = None

            if mlfc is not None and mlfc_clim is not None:
                mlfc_anom = calculate_anomaly(
                    mlfc,
                    mlfc_clim,
                    time_dim=time_dim,
                    clim_period=clim_period,
                )
            elif mlfc is not None:
                print("WARNING: corrected forecast climatology unavailable; omitting MLFC anomalies.")

            fc, an, mlfc = fc_anom, an_anom, mlfc_anom

        elif INCLUDE_CLIM_FC:
            # Conventional correction: fc - fc_clim + an_clim.
            # Preserve the original reconstruction via analysis anomalies.
            fc_clim_corrected = fc_anom + (an - an_anom)

    elif CATEGORY in {"anomaly", "anomaly_error"}:
        raise ValueError("Anomaly categories require climatologies.")

    if CATEGORY in {"error", "absolute_error", "anomaly_error"}:
        fc = fc - an
        mlfc = mlfc - an if mlfc is not None else None
        fc_clim_corrected = (
            fc_clim_corrected - an
            if fc_clim_corrected is not None
            else None
        )
        an = None

        if CATEGORY == "absolute_error":
            fc = abs(fc)
            mlfc = abs(mlfc) if mlfc is not None else None
            fc_clim_corrected = (
                abs(fc_clim_corrected)
                if fc_clim_corrected is not None
                else None
            )

    elif CATEGORY not in {"raw", "anomaly"}:
        raise ValueError(f"Unsupported timeseries category: {CATEGORY!r}")

    return {
        "Forecast": fc,
        "Corrected forecast": mlfc,
        "Analysis": an,
        "Clim-corrected forecast": fc_clim_corrected,
    }

# ==========================================================
# Spatial and temporal selection
# ==========================================================

def subset_timeseries_region(
    da: xr.DataArray | None,
    region: dict | None,
) -> xr.DataArray | None:
    if da is None or region is None:
        return da

    lat_dim = da.earthml.guessed_dims.latitude
    lon_dim = da.earthml.guessed_dims.longitude

    if lat_dim is None or lon_dim is None:
        raise ValueError("Could not identify latitude/longitude dimensions.")

    # Normalize longitudes to [-180, 180].
    if float(da[lon_dim].max()) > 180:
        lon = ((da[lon_dim] + 180) % 360) - 180
        da = da.assign_coords({lon_dim: lon}).sortby(lon_dim)

    region_type = region.get("type", "rectangle")

    # ----------------------------------------------------------
    # Rectangle
    # ----------------------------------------------------------

    if region_type == "rectangle":
        lat0, lat1 = region["lat_range"]
        lon0, lon1 = region["lon_range"]

        lat_ascending = bool(da[lat_dim].values[0] <= da[lat_dim].values[-1])
        lat0, lat1 = sorted((lat0, lat1), reverse=not lat_ascending)
        da = da.sel({lat_dim: slice(lat0, lat1)})

        # A full longitude interval should not collapse to a single meridian.
        if abs(lon1 - lon0) >= 360:
            return da

        lon0 = ((lon0 + 180) % 360) - 180
        lon1 = ((lon1 + 180) % 360) - 180

        if lon0 <= lon1:
            lon_ascending = bool(da[lon_dim].values[0] <= da[lon_dim].values[-1])
            bounds = (lon0, lon1) if lon_ascending else (lon1, lon0)
            return da.sel({lon_dim: slice(*bounds)})

        # Dateline-crossing rectangle.
        return da.where(
            (da[lon_dim] >= lon0) | (da[lon_dim] <= lon1),
            drop=True,
        )

    # ----------------------------------------------------------
    # Polygon
    # ----------------------------------------------------------

    if region_type == "polygon":
        coordinates = np.array(region["coordinates"], dtype=float, copy=True)
        coordinates[:, 0] = ((coordinates[:, 0] + 180) % 360) - 180

        lon2d, lat2d = np.meshgrid(
            da[lon_dim].values,
            da[lat_dim].values,
        )

        points = np.column_stack([lon2d.ravel(), lat2d.ravel()])
        mask = MplPath(coordinates).contains_points(points).reshape(lat2d.shape)

        mask_da = xr.DataArray(
            mask,
            coords={lat_dim: da[lat_dim], lon_dim: da[lon_dim]},
            dims=(lat_dim, lon_dim),
        )

        return da.where(mask_da)

    raise ValueError(
        f"Unsupported region type {region_type!r}. "
        "Choose 'rectangle' or 'polygon'."
    )


def apply_rolling_mean(
    da: xr.DataArray | None,
    *,
    time_dim: str,
    window: int | None,
    center: bool,
    min_periods: int,
) -> xr.DataArray | None:
    if da is None or window is None:
        return da

    return da.rolling(
        {time_dim: window},
        center=center,
        min_periods=min_periods,
    ).mean(skipna=True)


def prepare_plot_series(
    fields: FieldSeries,
    *,
    leadtime_dim: str,
    leadtime: object,
    time_dim: str,
    realization_dim: str,
) -> tuple[FieldSeries, FieldSeries]:
    """Select a leadtime, smooth and separate central and member series."""

    series: FieldSeries = {}
    member_series: FieldSeries = {}

    for name, da in fields.items():
        if da is None:
            continue

        da = da.sel({leadtime_dim: leadtime})
        da = apply_rolling_mean(
            da,
            time_dim=time_dim,
            window=ROLLING_MEAN_WINDOW,
            center=ROLLING_MEAN_CENTER,
            min_periods=ROLLING_MEAN_MIN_PERIODS,
        )

        if da is None:
            continue

        if name != "Analysis" and realization_dim in da.dims:
            # Keep neural seeds in the central series, and reduce them only
            # for the physical member curves (the renderer expects one member axis).
            if PLOT_SINGLE_MEMBERS or PHYSICAL_SPREAD is not None:
                member_series[name] = (
                    da.mean("neural_member", skipna=True, keep_attrs=True)
                    if "neural_member" in da.dims
                    else da
                )

            series[name] = (
                da.mean(realization_dim, skipna=True, keep_attrs=True)
                if PLOT_ENS_MEAN
                else None
            )

            if (
                not PLOT_ENS_MEAN
                and "neural_member" in da.dims
                and (PLOT_NEURAL_MEMBERS or NEURAL_SPREAD is not None)
            ):
                raise ValueError(
                    "Enable PLOT_ENS_MEAN to plot neural ensembles of physical ensembles."
                )

        else:
            series[name] = da

    return series, member_series

# ==========================================================
# Plotting
# ==========================================================

def plot_timeseries(
    s: Settings,
    *,
    fields: FieldSeries,
    location: str,
    leadtime: object,
    leadtime_dim: str,
    time_dim: str,
    spatial_dims: tuple[str, str],
    realization_dim: str,
    valid_time_range: tuple[str, str],
    climatology_times: pd.DatetimeIndex | None = None,
) -> int:
    fc = require_field(fields, "Forecast").sel({leadtime_dim: leadtime})

    label = safe_label(lead_label(fc, leadtime, leadtime_dim))

    rolling_label = (
        f" roll {ROLLING_MEAN_WINDOW} "
        if ROLLING_MEAN_WINDOW is not None
        else ""
    )

    rolling_filename = (
        f"_roll{ROLLING_MEAN_WINDOW}"
        if ROLLING_MEAN_WINDOW is not None
        else ""
    )

    output_dir = (
        s.plot_dir
        / "timeseries"
        / "fields"
        / CATEGORY
        / f"time_{safe_label(valid_time_range)}_loc_{location}"
        / LEADTIME_AGG_MODE
    )

    if CATEGORY in {"anomaly", "anomaly_error"} or INCLUDE_CLIM_FC:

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

    out_file = (
        output_dir
        / f"{s.var_fc}_lead_{label}_{CATEGORY}{rolling_filename}_timeseries.png"
    )

    if out_file.exists() and not REGENERATE_PLOTS:
        return 0

    series, member_series = prepare_plot_series(
        fields,
        leadtime_dim=leadtime_dim,
        leadtime=leadtime,
        time_dim=time_dim,
        realization_dim=realization_dim,
    )

    if not any(da is not None for da in series.values()) and not member_series:
        print(f"WARNING: No enabled series for {s.output_name}, leadtime={leadtime}.")
        return 0

    category_title = "" if CATEGORY == "raw" else f" {CATEGORY.replace('_', ' ')} "

    title = (
        f"{VARIABLE_NAMES.get(s.var_fc, s.var_fc.upper())}"
        f"{category_title}"
        f"{rolling_label}"
        f"\u00b7 lead={label}"
        if PLOT_TITLE
        else ""
    )

    start, end = map(pd.Timestamp, valid_time_range)

    out_file.parent.mkdir(parents=True, exist_ok=True)

    plot_field_timeseries(
        series=series,
        member_series=member_series,
        var=s.var_fc,
        title=title,
        out_file=out_file,
        time_dim=time_dim,
        spatial_dims=spatial_dims,
        realization_dim=realization_dim,
        train_end=s.train_end if start <= pd.Timestamp(s.train_end) <= end else None,
        val_end=s.val_end if start <= pd.Timestamp(s.val_end) <= end else None,
        plot_single_members=PLOT_SINGLE_MEMBERS,
        physical_spread=PHYSICAL_SPREAD,
        plot_neural_members=PLOT_NEURAL_MEMBERS,
        neural_spread=NEURAL_SPREAD,
        member_linestyle="-",
        series_linestyle="--" if PLOT_ENS_MEAN else "-",
        plot_title=PLOT_TITLE,
        plot_labels=PLOT_LABELS,
        title_size=TITLE_SIZE,
        label_size=LABEL_SIZE,
        tick_size=TICK_SIZE,
        dpi=DPI,
        series_offsets=SERIES_OFFSETS if OFFSET_PLOTS else None,
    )

    return int(out_file.is_file())


# ==========================================================
# Experiment workflow
# ==========================================================

def plot_experiment(
    s: Settings,
    *,
    climatology_times: pd.DatetimeIndex | None = None,
) -> int:
    validate_leadtimes(s)

    valid_time_range, mlfc_path = resolve_data_selection(s)
    lat_range, lon_range = resolve_spatial_range(s)

    interpolate = (
        s.interpolate_analysis
        if INTERPOLATE is None
        else INTERPOLATE
    )

    clim_period = s.clim_period if CLIM_PERIOD is None else CLIM_PERIOD

    print(
        f"Generate {LEADTIME_AGG_MODE} {CATEGORY} timeseries "
        f"for {(s.var_an, s.var_fc)} in {s.region_name} "
        f"(lon={lon_range}, lat={lat_range})"
    )

    # ----------------------------------------------------------
    # Load and aggregate physical fields
    # ----------------------------------------------------------

    datasets = load_fields(
        s,
        time_range=valid_time_range,
        lat_range=lat_range,
        lon_range=lon_range,
        interpolate=interpolate,
        mlfc_path=mlfc_path,
    )

    fields = get_field_arrays(prepare_leadtimes(datasets, s), s)
    fc = require_field(fields, "fc")

    dims = fc.earthml.guessed_dims
    time_dim = dims.time
    lat_dim = dims.latitude
    lon_dim = dims.longitude
    realization_dim = dims.realization or "realization"
    leadtime_dim = dims.leadtime

    if (
        time_dim is None
        or lat_dim is None
        or lon_dim is None
        or leadtime_dim is None
        or leadtime_dim not in fc.dims
    ):
        raise ValueError(f"Could not identify required forecast dimensions: {fc.dims}")

    if fc.sizes[time_dim] == 0:
        print(f"WARNING: No forecast timestamps for {s.output_name}.")
        return 0

    # ----------------------------------------------------------
    # Climatologies (only when the selected category needs them)
    # ----------------------------------------------------------

    anomaly_category = CATEGORY in {"anomaly", "anomaly_error"}
    climatologies = None

    if anomaly_category or INCLUDE_CLIM_FC:

        clim_datasets = load_climatologies(
            s,
            clim_period=clim_period,
            lat_range=lat_range,
            lon_range=lon_range,
            interpolate=interpolate,
            include_mlfc=anomaly_category and fields["mlfc"] is not None,
            climatology_times=climatology_times,
        )

        climatologies = get_field_arrays(
            prepare_leadtimes(clim_datasets, s),
            s,
        )

    category_fields = prepare_category_fields(
        fields,
        climatologies,
        time_dim=time_dim,
        clim_period=clim_period,
    )

    # ----------------------------------------------------------
    # Locations and leadtimes
    # ----------------------------------------------------------

    n_saved = 0

    for location, region in LOCATIONS.items():
        location_fields = {
            name: subset_timeseries_region(da, region)
            for name, da in category_fields.items()
        }

        location_fc = require_field(location_fields, "Forecast")

        if any(location_fc.sizes[dim] == 0 for dim in (lat_dim, lon_dim, time_dim)):
            print(f"WARNING: Empty field selection for {s.output_name}, location={location}.")
            continue

        for leadtime in location_fc[leadtime_dim].values:
            n_saved += plot_timeseries(
                s,
                fields=location_fields,
                location=location,
                leadtime=leadtime,
                leadtime_dim=leadtime_dim,
                time_dim=time_dim,
                spatial_dims=(lat_dim, lon_dim),
                realization_dim=realization_dim,
                valid_time_range=valid_time_range,
                climatology_times=climatology_times,
            )

    return n_saved


# ==========================================================
# Main
# ==========================================================

def main() -> None:
    root, settings = get_selection()

    print(
        f"Found {len(settings)} matching "
        f"experiment(s) in {root}"
    )

    # ----------------------------------------------------------
    # Climatology timestamp selection
    # ----------------------------------------------------------

    anomaly_category = CATEGORY in {"anomaly", "anomaly_error"}

    climatology_selections = get_climatology_times(
        settings,
        time_range=CLIM_TIME_RANGE,
        alignment=(
            CLIMATOLOGY_ALIGNMENT
            if anomaly_category and PLOT_MLFC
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

        n_saved += plot_experiment(
            s,
            climatology_times=climatology_times,
        )

    print(f"Done. Saved {n_saved} plots.")


if __name__ == "__main__":
    main()
