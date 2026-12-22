from dataclasses import replace
from pathlib import Path
from typing import Literal

from selection import (
    OROGRAPHY_PATH,
    configure_matplotlib,
    get_selection,
)

configure_matplotlib()

import pandas as pd
import xarray as xr

from earthml import ClimPeriod, Settings
from earthml.metrics import (
    STD_REFERENCE_METRICS,
    ImprovementUnit,
    LeadtimeAgg,
    is_deterministic,
    metric_improved_indicator,
    get_initialization_times,
)
from earthml.plots import lead_label, plot_metric_timeseries, safe_label
from earthml.plots.utils import get_improvement_unit_from_model

from metrics import (
    ClimatologyAlignment,
    MetricDatasets,
    ModelComparison,
    ModelName,
    TimeRange,
    calculate_metric_comparisons,
    calculate_model_metrics,
    get_climatology_times,
    get_required_models,
    initialization_times_hash,
    prepare_metric_datasets,
)
from spatial import subset_spatial_region

# ==========================================================
# Plot generation
# ==========================================================

PLOT_ABSOLUTE_TIMESERIES = True
PLOT_IMPROVEMENT_TIMESERIES = True
REGENERATE_PLOTS = True
SKIP_INCOMPLETE_EXPERIMENTS = True

# ==========================================================
# Data processing
# ==========================================================

INTERPOLATE: bool | None = None
BUILD_ANALYSIS = True
RECALCULATE_CLIMATOLOGY = False

# ==========================================================
# Physical ensemble
# ==========================================================

PLOT_PHYSICAL_MEMBERS = False
PLOT_PHYSICAL_SPREAD = False
PHYSICAL_SPREAD: Literal["std", "minmax"] = "std"

PHYSICAL_MEMBER_ALPHA = 0.25
PHYSICAL_MEMBER_LINEWIDTH = 0.6
PHYSICAL_MEMBER_LINESTYLE = "-"

# ==========================================================
# Neural ensemble
# ==========================================================

PLOT_NEURAL_MEMBERS = False
PLOT_NEURAL_SPREAD = False
NEURAL_SPREAD: Literal["std", "minmax"] = "minmax"

NEURAL_SPREAD_ALPHA = 0.18
NEURAL_MEMBER_ALPHA = 0.35
NEURAL_MEMBER_LINEWIDTH = 0.7
NEURAL_MEMBER_LINESTYLE = "-"

# ==========================================================
# Plot settings
# ==========================================================

PLOT_TITLE = True
PLOT_LABELS = True
PLOT_LEGEND = True

TIMESERIES_ZERO_LINE = True
TIMESERIES_MEAN_LINE = True

TITLE_SIZE = 30
LABEL_SIZE = 30
TICK_SIZE = 25
FIGSIZE = (20, 10)
DPI = 300

MODEL_COLORS = {
    "fc": "tab:blue",
    "mlfc": "tab:green",
    "clim-fc": "tab:orange",
}

MODEL_LINESTYLES = {
    "fc": "-",
    "mlfc": "-",
    "clim-fc": "--",
}

TIMESERIES_LINEWIDTH = 1.5
TIMESERIES_MEAN_LINEWIDTH = 1.5
TIMESERIES_MEAN_LINESTYLE = "--"

# ==========================================================
# Absolute timeseries configuration
# ==========================================================

PLOT_MODELS: tuple[ModelName, ...] = (
    "fc",
    # "clim-fc",
    "mlfc",
)

METRIC_LIMITS: tuple[float, float] | None = None

# ==========================================================
# Improvement timeseries configuration
# ==========================================================

METRIC_IMPROVEMENT_LIMITS: dict[ImprovementUnit, tuple[float, float] | None] = {
    "Δ": None,
    "%": None,
    "normalized": None,
}

MODEL_COMPARISONS: tuple[ModelComparison, ...] = (
    ("fc", "mlfc"),
    # ("fc", "clim-fc"),
    # ("clim-fc", "mlfc"),
)

IMPROVEMENT_UNITS: tuple[ImprovementUnit, ...] | None = ("%", "Δ")
TIMESERIES_IMPROVED_PERCENTAGE = True

# ==========================================================
# Rolling mean
# ==========================================================

# Number of metric samples, not number of days.
ROLLING_MEAN_WINDOW: int | None = None
# ROLLING_MEAN_WINDOW = 30
ROLLING_MEAN_CENTER = True
ROLLING_MEAN_MIN_PERIODS = 1

# ==========================================================
# Timeseries extrema
# ==========================================================

EXTREMA_PERIODS: tuple[
    Literal["train", "val", "test", "full"],
    ...,
] = ("test",)

EXTREMA_N_MIN = 5
EXTREMA_N_MAX = 20

# EXTREMA_MIN_RANKS = None
# EXTREMA_MAX_RANKS = None
EXTREMA_MIN_RANKS: tuple[int, ...] | None = (4,)
EXTREMA_MAX_RANKS: tuple[int, ...] | None = (14,)

EXTREMA_ANNOTATE = True
EXTREMA_PRINT = True

# ==========================================================
# Timeseries annotations
# ==========================================================

ANNOTATE_TIMES: tuple[str, ...] = (
    # "2025-08-17 12:00", # W4 mslp 72h
    # "2025-08-18 12:00", # B1 mslp 72h
)

# ==========================================================
# Climatology
# ==========================================================

CLIM_PERIOD: ClimPeriod | None = ClimPeriod.MONTH
CLIM_ROLLING_WINDOW: int | None = None
# CLIM_PERIOD = ClimPeriod.DAYOFYEAR_HOUR
# CLIM_ROLLING_WINDOW = 31
# CLIM_PERIOD = ClimPeriod.DAYOFYEAR

PERIOD_REFERENCE: Literal["init", "valid"] = "init"

# ==========================================================
# Time selection
# ==========================================================

TIME_RANGE: TimeRange = "test"
# TIME_RANGE = ("2025-02-01", "2025-02-28")

CLIM_TIME_RANGE: TimeRange = "train"
# CLIM_TIME_RANGE = "train_val"

CLIMATOLOGY_ALIGNMENT: ClimatologyAlignment = "common"
# CLIMATOLOGY_ALIGNMENT = "experiment"
# CLIMATOLOGY_ALIGNMENT = "strict"

INFERENCE_PERIOD: TimeRange | None = None

PERIODS_REQUESTED = ["all"]

# ==========================================================
# Leadtime aggregation and selection
# ==========================================================

LEADTIME_AGG_MODE: LeadtimeAgg = "single"
LEADTIMES: list[int] | None = None
# LEADTIMES = [24, 48, 72]

# ==========================================================
# Metrics
# ==========================================================

METRICS = [
    # ------------------------------------------------------
    # Deterministic absolute fields
    # ------------------------------------------------------
    # "bias",
    "rmse",
    # "scc",
    # "mae",
    # "mse",
    # "nrmse",
    # "r2",

    # ------------------------------------------------------
    # Gradients
    # ------------------------------------------------------
    # "fc_grad_mag",
    # "an_grad_mag",
    # "grad_rmse",

    # ------------------------------------------------------
    # Deterministic anomaly fields
    # ------------------------------------------------------
    # "bias_anom",
    # "rmse_anom",
    # "scc_anom",
    # "mae_anom",
    # "mse_anom",
    # "nrmse_anom",
    # "r2_anom",

    # ------------------------------------------------------
    # Anomaly gradients
    # ------------------------------------------------------
    # "fc_anom_grad_mag",
    # "an_anom_grad_mag",
    # "grad_rmse_anom",

    # ------------------------------------------------------
    # Skill vs climatology
    # ------------------------------------------------------
    # "mse_skill_clim",
    # "rmse_skill_clim",
    # "mae_skill_clim",
    # "mse_anom_skill_clim",
    # "rmse_anom_skill_clim",
    # "mae_anom_skill_clim",

    # ------------------------------------------------------
    # Ensemble / probabilistic
    # ------------------------------------------------------
    # "ens_member_rmse",
    # "mean_member_rmse",
    # "spread",
    # "spread_skill_ratio",
    # "crps",

    # ------------------------------------------------------
    # Brier terciles
    # ------------------------------------------------------
    # "brier_lower",
    # "brier_middle",
    # "brier_upper",

    # ------------------------------------------------------
    # Ensemble / probabilistic anomalies
    # ------------------------------------------------------
    # "ens_member_rmse_anom",
    # "mean_member_rmse_anom",
    # "spread_anom",
    # "spread_anom_skill_ratio",
    # "crps_anom",

    # ------------------------------------------------------
    # Anomaly Brier terciles
    # ------------------------------------------------------
    # "brier_anom_lower",
    # "brier_anom_middle",
    # "brier_anom_upper",

    # ------------------------------------------------------
    # Ensemble skill vs climatology
    # ------------------------------------------------------
    # "ens_member_mse_skill_clim",
    # "mean_member_mse_skill_clim",
    # "ens_member_mse_anom_skill_clim",
    # "mean_member_mse_anom_skill_clim",
]

# ==========================================================
# Spatial subset
# ==========================================================

# LOCATIONS = SEA_LOCATIONS
# LOCATIONS = CITY_LOCATIONS
LOCATIONS: dict[str, dict | None] = {"all": None}

# LOCATIONS = {
#     "Central ConUS": {
#         "type": "rectangle",
#         "lat_range": (30, 45),
#         "lon_range": (-108, -90),
#     },
# }

# ==========================================================
# Experiment validation
# ==========================================================

def validate_plot_configuration() -> None:
    if not (PLOT_ABSOLUTE_TIMESERIES or PLOT_IMPROVEMENT_TIMESERIES):
        raise ValueError("No timeseries plot types enabled.")

    if PLOT_ABSOLUTE_TIMESERIES and not PLOT_MODELS:
        raise ValueError("No absolute timeseries models selected.")

    if PLOT_IMPROVEMENT_TIMESERIES and not MODEL_COMPARISONS:
        raise ValueError("No model comparisons selected.")

    if not METRICS or not PERIODS_REQUESTED or not LOCATIONS:
        raise ValueError("Select at least one metric, period and location.")

    if PERIOD_REFERENCE == "valid" and LEADTIME_AGG_MODE == "aggregated":
        raise ValueError(
            "Valid-time grouping requires single leadtimes or seasonal_window."
        )

    if ROLLING_MEAN_WINDOW is not None and not (
        1 <= ROLLING_MEAN_MIN_PERIODS <= ROLLING_MEAN_WINDOW
    ):
        raise ValueError("Invalid rolling window/min_periods configuration.")

# ==========================================================
# Dataset preparation
# ==========================================================

def subset_metric_datasets(
    datasets: MetricDatasets,
    region: dict | None,
) -> MetricDatasets:
    if region is None:
        return datasets

    return replace(
        datasets,
        an=subset_spatial_region(datasets.an, region),
        an_clim=subset_spatial_region(datasets.an_clim, region),
        models={
            model: subset_spatial_region(ds, region)
            for model, ds in datasets.models.items()
        },
        climatologies={
            model: subset_spatial_region(ds, region)
            for model, ds in datasets.climatologies.items()
        },
    )


def get_metric_kwargs(
    *,
    period: str,
    period_dim: str,
    leadtime_agg_coord: str,
) -> dict:
    return {
        "metric_kind": "timeseries",
        "leadtime_agg": LEADTIME_AGG_MODE,
        "leadtime_agg_coord": leadtime_agg_coord,
        "period_reference": PERIOD_REFERENCE,
        "period_dim": period_dim,
        "periods_requested": [period],
        "orography_path": OROGRAPHY_PATH,
        "neural_agg": "member",
        "align": False,
        "fair_correction": False,
    }


def calculate_member_metrics(
    s: Settings,
    datasets: MetricDatasets,
    *,
    metric_kwargs: dict,
) -> dict[ModelName, xr.Dataset]:
    if not PLOT_ABSOLUTE_TIMESERIES or not (
        PLOT_PHYSICAL_MEMBERS or PLOT_PHYSICAL_SPREAD
    ):
        return {}

    deterministic_metrics = [m for m in METRICS if is_deterministic(m)]
    if not deterministic_metrics:
        return {}

    eligible_models = {
        model: ds
        for model, ds in datasets.models.items()
        if model in PLOT_MODELS
        and datasets.realization_dim is not None
        and datasets.realization_dim in ds.dims
    }

    if not eligible_models:
        return {}

    member_datasets = replace(
        datasets,
        models=eligible_models,
        climatologies={
            model: datasets.climatologies[model]
            for model in eligible_models
        },
    )

    return calculate_model_metrics(
        s,
        member_datasets,
        metrics=deterministic_metrics,
        deterministic_realization_agg=False,
        include_improvement_metrics=False,
        **metric_kwargs,
    )

# ==========================================================
# Timeseries preparation
# ==========================================================

def select_period(
    ds: xr.Dataset,
    *,
    period_dim: str,
    period: str,
) -> xr.Dataset:
    if not ds.data_vars:
        return ds

    if period_dim not in ds.dims:
        raise ValueError(f"Metric dataset has no period dimension {period_dim!r}.")

    if period not in ds[period_dim].values:
        return xr.Dataset()

    return ds.sel({period_dim: period}, drop=True)


def apply_rolling_mean(
    da: xr.DataArray,
    *,
    time_dim: str,
) -> xr.DataArray:
    if ROLLING_MEAN_WINDOW is None:
        return da

    if time_dim not in da.dims:
        raise ValueError(f"Could not find time dimension {time_dim!r}.")

    return da.rolling(
        {time_dim: ROLLING_MEAN_WINDOW},
        center=ROLLING_MEAN_CENTER,
        min_periods=ROLLING_MEAN_MIN_PERIODS,
    ).mean(skipna=True, keep_attrs=True)


def calculate_improved_percentage(
    baseline: xr.Dataset,
    target: xr.Dataset,
    *,
    metric: str,
    time_dim: str,
) -> xr.DataArray:
    reference_metric = STD_REFERENCE_METRICS.get(metric)

    indicator = metric_improved_indicator(
        baseline[metric],
        target[metric],
        metric,
        reference=baseline[reference_metric] if reference_metric is not None else None,
    )

    # Preserve the original diagnostic: calculate the fraction of improved
    # samples before rolling, separately for each neural member.
    percentage = 100 * indicator.mean(time_dim, skipna=True)

    if "neural_member" in percentage.dims:
        percentage = percentage.mean("neural_member", skipna=True)

    return percentage


def select_lead_series(
    da: xr.DataArray,
    *,
    leadtime_dim: str,
    lead_value: object,
    time_dim: str,
) -> xr.DataArray:
    selected = da.sel({leadtime_dim: [lead_value]})
    return apply_rolling_mean(selected, time_dim=time_dim)

# ==========================================================
# Plot metadata and rendering
# ==========================================================

def get_plot_kwargs(
    s: Settings,
    datasets: MetricDatasets,
    *,
    period_dim: str,
    period: str,
    location: str,
    location_config: dict | None,
    leadtime_dim: str,
) -> dict:
    rolling_label = (
        f"\nroll {ROLLING_MEAN_WINDOW}"
        if ROLLING_MEAN_WINDOW is not None
        else ""
    )

    location_label = f" · {location}" if location_config is not None else ""
    period_label = f" · {period_dim}={period}" if period != "all" else ""

    return {
        "var": s.var_fc,
        "time_range": datasets.time_range,
        "time_dim": datasets.time_dim,
        "leadtime_dim": leadtime_dim,
        "realization_dim": datasets.realization_dim or "realization",
        "train_start": s.train_start,
        "train_end": s.train_end,
        "val_end": s.val_end,
        "test_end": s.test_end,

        # Physical ensemble
        "physical_spread": PHYSICAL_SPREAD if PLOT_PHYSICAL_SPREAD else None,
        "plot_single_members": PLOT_PHYSICAL_MEMBERS,
        "physical_member_alpha": PHYSICAL_MEMBER_ALPHA,
        "physical_member_linewidth": PHYSICAL_MEMBER_LINEWIDTH,
        "physical_member_linestyle": PHYSICAL_MEMBER_LINESTYLE,

        # Neural ensemble
        "neural_spread": NEURAL_SPREAD if PLOT_NEURAL_SPREAD else None,
        "neural_spread_alpha": NEURAL_SPREAD_ALPHA,
        "plot_neural_members": PLOT_NEURAL_MEMBERS,
        "neural_member_alpha": NEURAL_MEMBER_ALPHA,
        "neural_member_linewidth": NEURAL_MEMBER_LINEWIDTH,
        "neural_member_linestyle": NEURAL_MEMBER_LINESTYLE,

        # Main curves and temporal means
        "model_colors": MODEL_COLORS,
        "model_linestyles": MODEL_LINESTYLES,
        "timeseries_linewidth": TIMESERIES_LINEWIDTH,
        "timeseries_mean_line": TIMESERIES_MEAN_LINE,
        "timeseries_mean_linewidth": TIMESERIES_MEAN_LINEWIDTH,
        "timeseries_mean_linestyle": TIMESERIES_MEAN_LINESTYLE,

        # Extrema and annotation
        "extrema_periods": EXTREMA_PERIODS,
        "extrema_n_min": EXTREMA_N_MIN,
        "extrema_n_max": EXTREMA_N_MAX,
        "extrema_min_ranks": EXTREMA_MIN_RANKS,
        "extrema_max_ranks": EXTREMA_MAX_RANKS,
        "extrema_annotate": EXTREMA_ANNOTATE,
        "extrema_print": EXTREMA_PRINT,
        "annotate_times": ANNOTATE_TIMES,

        # Plot
        "plot_title": PLOT_TITLE,
        "plot_labels": PLOT_LABELS,
        "plot_legend": PLOT_LEGEND,
        "x_label": period_dim.replace("_", " ").capitalize(),
        "title_suffix": rolling_label + location_label + period_label,
        "title_size": TITLE_SIZE,
        "label_size": LABEL_SIZE,
        "tick_size": TICK_SIZE,
        "figsize": FIGSIZE,
        "dpi": DPI,
    }


def get_output_dir(
    s: Settings,
    datasets: MetricDatasets,
    *,
    metric: str,
    period_dim: str,
    period: str,
    location: str,
    comparison_model: str | None = None,
) -> Path:
    root = s.plot_dir / "timeseries" / "metrics"

    if comparison_model is None:
        root = root / "absolute"
    else:
        root = root / "comparisons" / safe_label(comparison_model)

    clim_label = safe_label(
        datasets.clim_time_range
    )

    clim_times_hash = initialization_times_hash(
        datasets.climatology_times
    )

    if clim_times_hash is not None:
        clim_label += f"_th{clim_times_hash}"

    return (
        root
        / safe_label(period_dim)
        / safe_label(period)
        / f"time_{safe_label(datasets.time_range)}_loc_{safe_label(location)}"
        / metric
        / LEADTIME_AGG_MODE
        / f"clim_{clim_label}"
    )


def get_rolling_filename() -> str:
    if ROLLING_MEAN_WINDOW is None:
        return ""

    return f"_roll{ROLLING_MEAN_WINDOW}"

# ==========================================================
# Absolute timeseries
# ==========================================================

def plot_absolute_timeseries(
    s: Settings,
    datasets: MetricDatasets,
    metrics_by_model: dict[ModelName, xr.Dataset],
    members_by_model: dict[ModelName, xr.Dataset],
    *,
    period_dim: str,
    period: str,
    location: str,
    leadtime_dim: str,
    plot_kwargs: dict,
) -> int:
    saved = 0

    available_models = [
        model for model in PLOT_MODELS
        if model in metrics_by_model and metrics_by_model[model].data_vars
    ]

    if not available_models:
        return saved

    for metric in METRICS:
        if not all(metric in metrics_by_model[model] for model in available_models):
            print(f"Skipping {metric}: unavailable for one or more plot models.")
            continue

        arrays = [metrics_by_model[model][metric] for model in available_models]
        if not all(leadtime_dim in da.dims and datasets.time_dim in da.dims for da in arrays):
            print(f"Skipping {metric}: not a temporal metric with a leadtime dimension.")
            continue

        # Compare exactly the same leadtimes, without silently taking an intersection.
        lead_values = arrays[0][leadtime_dim].values
        for da in arrays[1:]:
            if not arrays[0][leadtime_dim].equals(da[leadtime_dim]):
                raise ValueError(f"Leadtimes differ between models for {metric}.")

        output_dir = get_output_dir(
            s, datasets,
            metric=metric,
            period_dim=period_dim,
            period=period,
            location=location,
        )

        for lead_value in lead_values:
            label = safe_label(lead_label(arrays[0], lead_value, leadtime_dim))
            filename = (
                f"{s.var_fc}_{metric}_{'-'.join(available_models)}"
                f"_lead_{label}{get_rolling_filename()}.png"
            )
            out_file = output_dir / filename

            if out_file.exists() and not REGENERATE_PLOTS:
                continue

            das = [
                select_lead_series(
                    da,
                    leadtime_dim=leadtime_dim,
                    lead_value=lead_value,
                    time_dim=datasets.time_dim,
                )
                for da in arrays
            ]

            das_member = []
            for model in available_models:
                member_ds = members_by_model.get(model)
                if member_ds is None or metric not in member_ds:
                    das_member.append(None)
                    continue

                da = select_lead_series(
                    member_ds[metric],
                    leadtime_dim=leadtime_dim,
                    lead_value=lead_value,
                    time_dim=datasets.time_dim,
                )

                # Represent physical spread across member metrics averaged over
                # neural seeds. Keep neural uncertainty in the main metric curves.
                if "neural_member" in da.dims:
                    da = da.mean("neural_member", skipna=True, keep_attrs=True)

                das_member.append(da)

            print(f"Saving timeseries {out_file}")
            plot_metric_timeseries(
                das,
                metric=metric,
                models=available_models,
                lead_value=lead_value,
                out_file=out_file,
                das_member=das_member,
                ylim=METRIC_LIMITS,
                timeseries_zero_line=TIMESERIES_ZERO_LINE and "bias" in metric,
                **plot_kwargs,
            )
            saved += 1

    return saved

# ==========================================================
# Improvement timeseries
# ==========================================================

def plot_improvement_timeseries(
    s: Settings,
    datasets: MetricDatasets,
    metrics_by_model: dict[ModelName, xr.Dataset],
    *,
    period_dim: str,
    period: str,
    location: str,
    leadtime_dim: str,
    plot_kwargs: dict,
) -> int:
    comparisons = calculate_metric_comparisons(
        metrics_by_model,
        metrics=METRICS,
        comparisons=MODEL_COMPARISONS,
        improvement_units=IMPROVEMENT_UNITS,
    )

    saved = 0

    for (baseline_model, target_model), comparison_metrics in comparisons.items():
        baseline = metrics_by_model[baseline_model]
        target = metrics_by_model[target_model]

        for metric, improvements in comparison_metrics.items():
            if not improvements:
                continue

            if datasets.time_dim not in baseline[metric].dims:
                print(f"Skipping improvement of {metric}: no time dimension.")
                continue

            improved_percentage = (
                calculate_improved_percentage(
                    baseline, target,
                    metric=metric,
                    time_dim=datasets.time_dim,
                )
                if TIMESERIES_IMPROVED_PERCENTAGE
                else None
            )

            for comparison_model, comparison_da in improvements.items():
                improvement_unit = get_improvement_unit_from_model(comparison_model)

                if improvement_unit not in ("%", "Δ", "normalized"):
                    raise ValueError(f"Invalid improvement model: {comparison_model!r}")

                if leadtime_dim not in comparison_da.dims:
                    raise ValueError(f"Missing leadtime dimension in {comparison_model}.")

                output_dir = get_output_dir(
                    s, datasets,
                    metric=metric,
                    period_dim=period_dim,
                    period=period,
                    location=location,
                    comparison_model=comparison_model,
                )

                for lead_value in comparison_da[leadtime_dim].values:
                    label = safe_label(lead_label(comparison_da, lead_value, leadtime_dim))
                    filename = (
                        f"{s.var_fc}_{metric}_{safe_label(comparison_model)}"
                        f"_lead_{label}{get_rolling_filename()}.png"
                    )
                    out_file = output_dir / filename

                    if out_file.exists() and not REGENERATE_PLOTS:
                        continue

                    percentage = None
                    if improved_percentage is not None:
                        selected_percentage = improved_percentage.sel({leadtime_dim: lead_value})
                        percentage = float(selected_percentage.compute().item())

                    da = select_lead_series(
                        comparison_da,
                        leadtime_dim=leadtime_dim,
                        lead_value=lead_value,
                        time_dim=datasets.time_dim,
                    )

                    print(f"Saving improvement timeseries {out_file}")
                    plot_metric_timeseries(
                        da,
                        metric=metric,
                        models=[comparison_model],
                        lead_value=lead_value,
                        out_file=out_file,
                        ylim=METRIC_IMPROVEMENT_LIMITS[improvement_unit],
                        timeseries_zero_line=TIMESERIES_ZERO_LINE,
                        timeseries_improved_percentage=percentage,
                        improvement_unit=improvement_unit,
                        **plot_kwargs,
                    )
                    saved += 1

    return saved

# ==========================================================
# Experiment workflow
# ==========================================================

def plot_experiment(
    s: Settings,
    *,
    climatology_times: pd.DatetimeIndex | None = None,
) -> int:
    required_models = get_required_models(
        PLOT_MODELS if PLOT_ABSOLUTE_TIMESERIES else (),
        MODEL_COMPARISONS if PLOT_IMPROVEMENT_TIMESERIES else (),
    )

    if LEADTIME_AGG_MODE != "single" and not s.seasonal_leadtime_windows:
        raise ValueError(f"No seasonal leadtime windows for {s.output_name}.")

    datasets = prepare_metric_datasets(
        s,
        time_range=TIME_RANGE,
        clim_time_range=CLIM_TIME_RANGE,
        inference_period=INFERENCE_PERIOD,
        leadtimes=LEADTIMES,
        clim_period=CLIM_PERIOD,
        clim_rolling_window=CLIM_ROLLING_WINDOW,
        interpolate=INTERPOLATE,
        build_analysis=BUILD_ANALYSIS,
        recalculate_climatology=RECALCULATE_CLIMATOLOGY,
        models=required_models,
        climatology_times=climatology_times,
        align_to_mlfc=True,
    )

    leadtime_dim = (
        datasets.leadtime_dim
        if LEADTIME_AGG_MODE == "single"
        else "leadtime_seasonal"
    )
    period_dim = f"{PERIOD_REFERENCE}_{datasets.clim_period.value}"

    print(
        f"Generate {LEADTIME_AGG_MODE} metric timeseries for {s.output_name}, "
        f"time={datasets.time_range}, clim={datasets.clim_time_range}, "
        f"leadtimes={datasets.leadtimes}"
    )

    saved = 0

    for location, location_config in LOCATIONS.items():
        print(f"Spatial subregion: {location}")
        location_datasets = subset_metric_datasets(datasets, location_config)

        # Calculate one period at a time: concatenating disjoint period time
        # axes first introduces NaN padding and can distort rolling windows.
        for period in dict.fromkeys(PERIODS_REQUESTED):
            metric_kwargs = get_metric_kwargs(
                period=period,
                period_dim=period_dim,
                leadtime_agg_coord=leadtime_dim,
            )

            metrics_by_model = calculate_model_metrics(
                s,
                location_datasets,
                metrics=METRICS,
                include_improvement_metrics=PLOT_IMPROVEMENT_TIMESERIES,
                improvement_units=IMPROVEMENT_UNITS,
                **metric_kwargs,
            )

            metrics_by_model = {
                model: select_period(ds, period_dim=period_dim, period=period)
                for model, ds in metrics_by_model.items()
            }

            members_by_model = calculate_member_metrics(
                s, location_datasets,
                metric_kwargs=metric_kwargs,
            )
            members_by_model = {
                model: select_period(ds, period_dim=period_dim, period=period)
                for model, ds in members_by_model.items()
            }

            if not any(ds.data_vars for ds in metrics_by_model.values()):
                print(f"WARNING: no metrics for {location}, {period_dim}={period}")
                continue

            plot_kwargs = get_plot_kwargs(
                s, location_datasets,
                period_dim=period_dim,
                period=period,
                location=location,
                location_config=location_config,
                leadtime_dim=leadtime_dim,
            )

            if PLOT_ABSOLUTE_TIMESERIES:
                saved += plot_absolute_timeseries(
                    s, location_datasets,
                    metrics_by_model,
                    members_by_model,
                    period_dim=period_dim,
                    period=period,
                    location=location,
                    leadtime_dim=leadtime_dim,
                    plot_kwargs=plot_kwargs,
                )

            if PLOT_IMPROVEMENT_TIMESERIES:
                saved += plot_improvement_timeseries(
                    s, location_datasets,
                    metrics_by_model,
                    period_dim=period_dim,
                    period=period,
                    location=location,
                    leadtime_dim=leadtime_dim,
                    plot_kwargs=plot_kwargs,
                )

    return saved

# ==========================================================
# Main
# ==========================================================

def main() -> None:
    validate_plot_configuration()

    root, settings = get_selection()

    required_models = get_required_models(
        PLOT_MODELS if PLOT_ABSOLUTE_TIMESERIES else (),
        MODEL_COMPARISONS if PLOT_IMPROVEMENT_TIMESERIES else (),
    )

    # ----------------------------------------------------------
    # Check evaluation data availability
    # ----------------------------------------------------------

    if "mlfc" in required_models:

        available_settings = []

        for s in settings:

            times = get_initialization_times(
                s,
                time_range=(
                    INFERENCE_PERIOD
                    if INFERENCE_PERIOD is not None
                    and TIME_RANGE in ("test", "full")
                    else TIME_RANGE
                ),
                inference_period=INFERENCE_PERIOD,
                skip_incomplete=SKIP_INCOMPLETE_EXPERIMENTS,
            )

            if times is not None:
                available_settings.append(s)

        settings = available_settings

    if not settings:
        print("No completed experiments available.")
        return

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
            if "mlfc" in required_models
            else "strict"
        ),
    )

    # ----------------------------------------------------------
    # Plot experiments
    # ----------------------------------------------------------

    saved = 0

    for s, climatology_times in zip(
        settings,
        climatology_selections,
        strict=True,
    ):

        saved += plot_experiment(
            s,
            climatology_times=climatology_times,
        )

    print(f"Done. Saved {saved} plots.")


if __name__ == "__main__":
    main()
