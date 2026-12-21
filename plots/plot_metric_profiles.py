from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from selection import (
    COMMON_PLOT_DIR,
    VARIABLES,
    configure_matplotlib,
    get_selection,
)

configure_matplotlib()

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from earthml import ClimPeriod, LeadtimeUnit, Settings

from earthml.metrics import (
    ImprovementAgg,
    LeadtimeAgg,
    MetricAgg,
    PeriodReference,
    get_aggregated_metric_improvements,
    get_required_improvement_metrics,
    get_scalar_metrics,
    is_deterministic,
    is_probabilistic,
)

from earthml.plots import plot_metric_profile, safe_label

from matplotlib.colors import to_rgb

from metrics import (
    MetricDatasets,
    ModelComparison,
    ModelName,
    TimeRange,
    get_required_models,
    prepare_metric_datasets,
    resolve_inference_selection,
)

# ==========================================================
# Model settings
# ==========================================================

PLOT_MODELS: tuple[ModelName, ...] = (
    "fc",
    "mlfc",
    # "clim-fc",
)

MODEL_COMPARISONS: tuple[ModelComparison, ...] = (
    ("fc", "mlfc"),
    # ("clim-fc", "mlfc"),
    # ("fc", "clim-fc"),
)

# ==========================================================
# Global flags
# ==========================================================

INTERPOLATE: bool | None = None

BUILD_ANALYSIS = True

RECALCULATE_CLIMATOLOGY = False
REGENERATE_PLOTS = True
MATERIALIZE_ONCE = False # compute metric datasets once before repeated plotting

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

PLOT_NEURAL_SPREAD = True
NEURAL_SPREAD: Literal["std", "minmax"] = "minmax"
NEURAL_SPREAD_ALPHA = 0.18

PLOT_NEURAL_MEMBERS = True
NEURAL_MEMBER_ALPHA = 0.35
NEURAL_MEMBER_LINEWIDTH = 0.7
NEURAL_MEMBER_LINESTYLE = "--"

# ==========================================================
# Plot generation
# ==========================================================

# Individual experiments
PLOT_INDIVIDUAL_LEADTIME_PROFILES = True
PLOT_INDIVIDUAL_CLIMATOLOGICAL_PROFILES = False

# Combined variables
PLOT_COMBINED_VARIABLE_LEADTIME_PROFILES = False
PLOT_COMBINED_VARIABLE_CLIMATOLOGICAL_PROFILES = False

# Combined experiments
PLOT_COMBINED_EXPERIMENT_LEADTIME_PROFILES = False
PLOT_COMBINED_EXPERIMENT_CLIMATOLOGICAL_PROFILES = False
PLOT_COMBINED_EXPERIMENT_AXIS_PROFILES = False

# ==========================================================
# Time selection
# ==========================================================

SPLIT_RANGE: list[Literal["train", "val", "test"]] = [
    # "train",
    # "val",
    "test",
]

TIME_RANGE: tuple[str, str] | None = None
# TIME_RANGE = ("2018-01-01", "2022-12-31")

INFERENCE_PERIOD: TimeRange | None = None
# INFERENCE_PERIOD = ("2025-01-01", "2025-10-31")

# None -> automatically select periods based on plot requests
# Otherwise, explicitly select the requested periods
PERIODS_REQUESTED: list[str] | None = None
# PERIODS_REQUESTED = ["01", "12"]

# ==========================================================
# Climatology
# ==========================================================

CLIM_TIME_RANGE: TimeRange = (
    "train" # seasonal
    # "train_val" # weather
)

CLIM_PERIOD: ClimPeriod | None = ClimPeriod.MONTH
CLIM_ROLLING_WINDOW = None
# CLIM_PERIOD: ClimPeriod = ClimPeriod.DAYOFYEAR_HOUR
# CLIM_ROLLING_WINDOW = 31
# CLIM_PERIOD: ClimPeriod = ClimPeriod.DAYOFYEAR
# CLIM_ROLLING_WINDOW = None

# Period grouping reference:
#   "init"  -> group metrics by forecast initialization time
#   "valid" -> group metrics by forecast valid time (init + lead time)
PERIOD_REFERENCE: PeriodReference = "valid"

# ==========================================================
# Metric aggregation
# ==========================================================

METRIC_AGG_MODE: MetricAgg = "timeseries_avg"
# "timeseries_avg"
# "spatial_avg"
# "global"

IMPROVEMENT_AGG_MODE: ImprovementAgg = "before"
# "after": aggregate model metrics, then calculate improvement
# "before": calculate local improvement, then aggregate

IMPROVEMENT_STATISTICS = ("value", "improved_percentage")
# IMPROVEMENT_STATISTICS = ("value",)
# IMPROVEMENT_STATISTICS = ("improved_percentage",)
# "improved_percentage": improved n. of samples for timeseries_avg, improved n. of gridpoints for spatial_avg

LEADTIME_AGG_MODE: LeadtimeAgg = "single"
# "single"
# "aggregated"
# "seasonal_window"

LEADTIMES: list[int] | None = None  # all configured leadtimes

# ==========================================================
# Metrics
# ==========================================================

METRICS = [
    # Deterministic metrics - absolute fields
    "bias",
    # "mae",
    # "mse",
    "rmse",
    # "nrmse",
    # "corr",
    # "scc",
    # "r2",
    # "fc_std",
    # "an_std",
    # "std_ratio",

    # Gradient metrics
    # "fc_grad_mag",
    # "an_grad_mag",
    # "grad_rmse",

    # MSE decomposition / calibration diagnostics
    # "mse_bias_component",
    # "mse_std_component",
    # "mse_corr_component",
    # "crmse",
    # "regression_slope",

    # Deterministic metrics - anomaly fields
    # "bias_anom",
    # "mae_anom",
    # "mse_anom",
    # "rmse_anom",
    # "nrmse_anom",
    # "acc",
    # "r2_anom",
    # "fc_anom_std",
    # "an_anom_std",
    # "std_ratio_anom",

    # Gradient metrics
    # "fc_anom_grad_mag",
    # "an_anom_grad_mag",
    # "grad_rmse_anom",

    # Anomaly MSE decomposition / calibration diagnostics
    # "mse_bias_component_anom",
    # "mse_std_component_anom",
    # "mse_corr_component_anom",
    # "crmse_anom",
    # "regression_slope_anom",

    # Skill scores vs climatology
    # "mse_skill_clim",
    # "mae_anom_skill_clim",
    # "mse_anom_skill_clim",
    # "rmse_anom_skill_clim",
    # "ens_member_mse_anom_skill_clim",
    # "mean_member_mse_anom_skill_clim",

    # Ensemble / probabilistic metrics - absolute fields
    # "ens_member_rmse",
    # "mean_member_rmse",
    # "spread",
    # "spread_skill_ratio",
    # "crps",
    # "rank_histogram",

    # Ensemble / probabilistic metrics - anomaly fields
    # "ens_member_rmse_anom",
    # "mean_member_rmse_anom",
    # "spread_anom",
    # "spread_anom_skill_ratio",
    # "crps_anom",
    # "rank_histogram_anom",

    # ROC AUC - anomaly terciles
    # "roc_anom_lower",
    # "roc_anom_middle",
    # "roc_anom_upper",
]

# ==========================================================
# Spatial subset
# ==========================================================

# ConUS
# LAT_RANGE = (50, 25)
# LON_RANGE = (-130, -60)

# Europe
# LAT_RANGE = (80, 30)
# LON_RANGE = (-30, 60)

# Pacific
# LAT_RANGE = (20, -20)
# LON_RANGE = (-195, -135)

# Whole configured region
LAT_RANGE = None
LON_RANGE = None

# ==========================================================
# Common profile styling
# ==========================================================

PLOT_TITLE = True
PLOT_LEGEND = True
PLOT_LEGEND_SEPARATE = True # save each plot legend as a separate PNG
PLOT_LEADTIME_DIFFERENCE = True

FIGSIZE = (16, 12)
TITLE_SIZE = 30
LABEL_SIZE = 30
LEGEND_SIZE = 20
LEGEND_NCOL = 1
TICK_SIZE = 20
DPI = 300

TITLE_STRFTIME = "%Y" # seasonal
# TITLE_STRFTIME = "%m.%Y" # weather

VARIABLE_NAME_TYPE: Literal["short", "long"] = "short"

MODEL_LABELS = {
    "fc": "FC",
    "mlfc": "MLFC",
    # "clim-fc": "Clim-corrected FC",
}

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

LEADTIME_DIFFERENCE_MODE: Literal["difference", "percentage", "normalized"] = "percentage"
LEADTIME_DIFFERENCE_COLOR = "tab:red"
LEADTIME_DIFFERENCE_LINESTYLE = "--"
LEADTIME_DIFFERENCE_LINEWIDTH = 4

PROFILE_LINEWIDTH = 4

COMPARISON_LABELS_MAP = {
    ("fc", "mlfc", "percentage"): "MLFC vs FC [%]",
    ("fc", "mlfc", "difference"): "MLFC vs FC [Δ]",
    ("fc", "mlfc", "normalized"): "MLFC vs FC [norm.]",
    ("fc", "mlfc", "improved_percentage"): "MLFC vs FC — Improved samples [%]",
}

# Custom profile bands (lower and upper offsets)
PROFILE_BAND_BOUNDS = {
    # "rmse": (-0.1, 0.1),
    # "mae": (-0.1, 0.1),
    # "bias": (-0.2, 0.2),
}

PROFILE_BAND_ALPHA = 0.18

# ==========================================================
# Fixed y-axis limits
# ==========================================================

# Missing metrics, or explicit None values, use automatic limits
PROFILE_YLIMS = {
    "absolute": {
        # Weather: day-of-year climatology
        # "bias": (-1, 1),
        # "rmse": (0, 2),
        # "corr": (0.5, 1.0),

        # Weather: monthly climatology
        # "bias": (-0.5, 0.5),
        # "rmse": (0.8, 1.8),   # only FC
        # "rmse": (0.5, 1.8),

        # "corr": (0.8, 1.0),   # only FC
        # "corr": (0.5, 1.0),
    },

    "percentage": {
        # "rmse": (-10, 10),
    },

    "difference": {
        # "bias": (0.10, 0.25), # temporal avg
        # "bias": (-0.1, 0.1), # spatial avg
        # "rmse": (0.10, 0.25),
        # "mae": (0, 0.2),
        # "scc": (0.0015, 0.0035),
        # "corr": (0.0005, 0.0035),
    },

    "normalized": {
        # "rmse": (-1, 1),
    },

    "improved_percentage": {
        metric: (0, 100)
        for metric in METRICS
    },
}

# ==========================================================
# Climatological profiles
# ==========================================================

# Climatological period in x axis, e.g. month, curves correspond to selected leadtimes

# If True, put all selected lead times in the same figure
# If False, generate one figure per lead time
COMBINE_CLIMATOLOGICAL_PROFILE_LEADTIMES = True

# How lead times are distinguished when combined:
#   "shades" -> shades of each model color
#   "colors" -> one distinct color per lead time
CLIMATOLOGICAL_LEADTIME_COLORS = "colors"

# Model distinction when lead times are encoded by color
CLIMATOLOGICAL_MODEL_LINESTYLES = {
    "fc": "-",
    "mlfc": "--",
    "clim-fc": ":",
}

# None -> use every available lead time
# WANTED_CLIMATOLOGICAL_PROFILE_LEADTIMES = [12, 24, 36, 48, 60, 72]
# WANTED_CLIMATOLOGICAL_PROFILE_LEADTIMES = [72]
WANTED_CLIMATOLOGICAL_PROFILE_LEADTIMES = None

# ==========================================================
# Combined-variable settings
# ==========================================================

# Plot one lead-time profile containing all selected variables

# Raw sources
# COMBINED_VARIABLE_SOURCE = "fc"
# COMBINED_VARIABLE_SOURCE = "mlfc"
# COMBINED_VARIABLE_SOURCE = "clim-fc"

# MLFC improvement over FC
COMBINED_VARIABLE_SOURCE = "mlfc-fc-difference"
# COMBINED_VARIABLE_SOURCE = "mlfc-fc-percentage"
# COMBINED_VARIABLE_SOURCE = "mlfc-fc-normalized"
# COMBINED_VARIABLE_SOURCE = "mlfc-fc-improved_percentage"

COMBINED_VARIABLE_PLOT_FOLDER = "variable_comparison"
COMBINED_VARIABLE_PLOT_LEGEND = False

# Combined-variable climatological profiles:
#   x = climatological period
#   color = variable
#   shade = lead time

# If True, put all selected lead times in one figure
# If False, generate one figure per lead time
COMBINE_COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIMES = False

# None -> use every available lead time
# COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIMES = [6,] # seasonal
COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIMES = [72,] # weather
# COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIMES = None

# When lead times are combined, use shades of each variable's base color
COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIME_COLORS = "shades"

VARIABLE_LABELS = {
    "mslp": "MSLP",
    "t2m": "T2M",
    "d2m": "D2M",
    "u10": "U10",
    "v10": "V10",
    "tcc": "TCC",

    "sst": "SST",
    "ssh": "SSH",
    "tprate": "TP rate",
}

VARIABLE_COLORS = {
    "mslp": "tab:blue",
    "t2m": "tab:red",
    "d2m": "tab:orange",
    "u10": "tab:green",
    "v10": "tab:purple",
    "tcc": "tab:brown",

    "sst": "tab:pink",
    "ssh": "tab:cyan",
    "tprate": "tab:olive",
}

# ==========================================================
# Combined-experiment profiles
# ==========================================================

COMBINED_PLOT_FOLDER = "profile_comparison"

COMPARISON_NAME: str | None = None  # default: selected campaign name

COMPARISON_LABELS = None

# COMPARISON_LABELS = [
#     "analysis",
#     "anomaly\n(monthly clim)",
#     "anomaly residual\n(monthly clim)",
#     "anomaly residual realization\n(monthly clim)",
#     "residual",
#     "residual realization",
# ]

# COMPARISON_LABELS = [
#     "1000",
#     "1200",
#     "1250",
#     "1300",
#     "1500",
#     "2000",
#     "264",
#     "500",
#     # "2474", # base experiment
#     "2316" # all leadtimes (weather)
# ]

# Analysis normalization ablation
# COMPARISON_LABELS = [
#     r"Input: $\mu$ channel only" "\n"
#     r"Analysis: $\mu$ channel only",

#     r"Input: $\mu,\sigma$ channel" "\n"
#     r"Analysis: $\mu,\sigma$ channel",

#     r"Input: $\mu$ channel, $\sigma$ sample" "\n"
#     r"Analysis: $\mu$ channel, $\sigma$ sample (input)",

#     r"Input: $\mu$ sample only" "\n"
#     r"Analysis: $\mu$ sample only (input)",

#     r"Input: $\mu$ sample, $\sigma$ channel" "\n"
#     r"Analysis: $\mu$ sample (input), $\sigma$ channel",

#     r"Input: $\mu,\sigma$ sample" "\n"
#     r"Analysis: $\mu,\sigma$ sample (input)",

#     r"Input: $\mu,\sigma$ sample" "\n"
#     r"Analysis: $\mu,\sigma$ sample (target)",
# ]

# Residual normalization ablation
# Residual mean is fixed to zero in all experiments
# COMPARISON_LABELS = [
#     r"Input: $\mu,\sigma$ channel" "\n"
#     r"Residual: $\sigma$ channel",

#     r"Input: $\mu,\sigma$ channel" "\n"
#     r"Residual: $\sigma$ sample (input)",

#     r"Input: $\mu$ channel, $\sigma$ sample" "\n"
#     r"Residual: $\sigma$ sample (input)",

#     r"Input: $\mu$ sample, $\sigma$ channel" "\n"
#     r"Residual: $\sigma$ sample (input)",

#     r"Input: $\mu,\sigma$ sample" "\n"
#     r"Residual: $\sigma$ channel",

#     r"Input: $\mu,\sigma$ sample" "\n"
#     r"Residual: $\sigma$ sample (input)",
# ]

# COMPARISON_LABELS = [
#     r"Sample $\mu/\sigma$ all encoding ConvNeXt",
#     r"Sample $\mu/\sigma$ clim and clim err encoding",
#     r"Sample $\mu/\sigma$ clim encoding",
#     # r"Sample $\mu/\sigma$ clim err encoding",
#     r"Sample $\mu/\sigma$ no encoding ConvNeXt",
#     r"Sample $\mu/\sigma$ no encoding",
#     # r"Sample $\mu/\sigma$ oro encoding",
#     r"Sample $\mu/\sigma$ seasonal encoding",
#     r"Sample $\mu/\sigma$ spatial encoding",
#     # r"Sample $\mu/\sigma$ oro, seasonal, spatial, temp -1,+1 encoding",
#     # r"Sample $\mu/\sigma$ spatial, temp -1,+1 encoding",
#     # r"Channel $\mu/\sigma$ temp -4,-3,-2,-1 encoding",
#     r"Sample $\mu/\sigma$ temp -4,-3,-2,-1 encoding",
#     r"Sample $\mu/\sigma$ oro, seasonal, spatial, temp -4,-3,-2,-1 encoding",
#     r"Residual sample $\mu/\sigma$, channel target all encoding",
#     r"Residual sample $\mu/\sigma$, channel target no encoding",
#     r"Residual sample $\mu/\sigma$, channel target no encoding ConvNeXt",
# ]

# COMPARISON_LABELS = [
#     r"Channel $\mu/\sigma$ 42 seed (1)",
#     r"Channel $\mu/\sigma$ 42 seed (2)",
#     r"Channel $\mu/\sigma$ 42 seed (3)",
#     r"Channel $\mu/\sigma$ 20 seed",
#     r"Channel $\mu/\sigma$ 40 seed",
#     r"Channel $\mu/\sigma$ 41 seed",
#     r"Channel $\mu/\sigma$ 43 seed",
#     r"Channel $\mu/\sigma$ 44 seed",
# ]

COMPARISON_COLORS = None

COMPARISON_LABEL_USE_INDEX = False # use numerical index for experiment curves and experiment-axis tick labels

COMPARISON_LABEL_FIELDS = {
    "seed": "seed",
    "extra_suffix_folder": "extra",
    "target_mode": "",
    "net_name": "net",
    "climatology_encoding": "clim",
    "climatology_error_encoding": "clim-err",
    "temporal_evolution_encoding": "temp",
    "extra_input_variables": "in-var",
    "seasonal_encoding": "seasonal",
    "spatial_encoding": "spatial",
    "orography_encoding": "oro",
    "normalization_input_mean": "input mean",
    "normalization_input_std": "input std",
    "normalization_target_mean": "target mean",
    "normalization_target_std": "target std",
    "sample_target_mean": "sample target mean renorm source",
    "sample_target_std": "sample target std renorm source",
    # "smaatunet_kwargs": "SmaAtUNet"
    "train_subsamples": "ts",
}

COMPARISON_LABEL_FIELDS_PER_LINE = 3

# ==========================================================
# Combined-experiment climatological profiles
# ==========================================================

# x = climatological period, e.g. month
# color = experiment
# shade/style = lead time when stacked

# Applies to both absolute MLFC metrics and MLFC-vs-FC improvements
# None -> use every available lead time
# COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIMES = [72]
COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIMES = None

# True -> stack all selected lead times in the same climatology figure
# False -> generate one climatology figure per lead time
COMBINE_COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIMES = False

# How lead times are distinguished in a stacked climatology figure:
#   "shades" -> keep one base color per experiment and vary shade by lead time
#   "colors" -> use distinct colors for lead times
COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIME_COLORS = "shades"
COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIME_SHADE_RANGE = (0.2, 1.0)

# ==========================================================
# Experiment-axis profiles
# ==========================================================

# x = experiment label
# y = metric at one selected lead time and climatological period
# This is especially useful for ablation studies such as sample size

# None -> use every available lead time
COMBINED_EXPERIMENT_AXIS_LEADTIMES = None
# COMBINED_EXPERIMENT_AXIS_LEADTIMES = [6]
# COMBINED_EXPERIMENT_AXIS_LEADTIMES = [72]

# Combine all selected lead times in one experiment-axis figure
COMBINE_COMBINED_EXPERIMENT_AXIS_LEADTIMES = True

# When combined: "shades" or "colors" for lead-time curves
COMBINED_EXPERIMENT_AXIS_LEADTIME_COLORS = "colors"
COMBINED_EXPERIMENT_AXIS_LEADTIME_SHADE_RANGE = (0.2, 1.0)

# Optional horizontal reference lines in absolute experiment-axis profiles
# COMBINED_EXPERIMENT_AXIS_REFERENCE_LINES = ("fc", "clim-fc")
COMBINED_EXPERIMENT_AXIS_REFERENCE_LINES = ("fc",)
# COMBINED_EXPERIMENT_AXIS_REFERENCE_LINES = () # disable

# Sort labels numerically when they start with a number, e.g.
# "264 samples", "500 samples", ..., "2474 samples"
COMBINED_EXPERIMENT_AXIS_SORT_NUMERIC = False

# Connect points after sorting. The experiment-specific marker colors
# still come from comparison_colors.
COMBINED_EXPERIMENT_AXIS_CONNECT = True

# None -> use comparison_name with underscores replaced by spaces
# COMBINED_EXPERIMENT_AXIS_LABEL = "Training samples"
# COMBINED_EXPERIMENT_AXIS_LABEL = "Target modes"
COMBINED_EXPERIMENT_AXIS_LABEL = "Normalization modes"
# COMBINED_EXPERIMENT_AXIS_LABEL = None
COMBINED_EXPERIMENT_AXIS_TICK_ROTATION = 45

IMPROVEMENT_UNITS = {
    "percentage": "%",
    "difference": "Δ",
    "normalized": "normalized",
    "improved_percentage": "improved_percentage",
}

# ==========================================================
# Prepared profile data
# ==========================================================

@dataclass(frozen=True)
class ProfileContext:
    time_range: tuple[str, str]
    lat_range: tuple[float, float] | None
    lon_range: tuple[float, float] | None
    leadtimes: tuple[int | float, ...]
    leadtime_unit: LeadtimeUnit
    leadtime_dim: str
    clim_period: ClimPeriod
    period_dim: str
    periods_requested: tuple[str, ...]

    @property
    def leadtime_label(self) -> str:
        return f"Lead time [{self.leadtime_unit.value}]"

    @property
    def period_label(self) -> str:
        return get_period_profile_label(PERIOD_REFERENCE, self.clim_period)

    def group_key(self) -> tuple:
        return (
            self.time_range,
            self.lat_range,
            self.lon_range,
            self.leadtimes,
            self.leadtime_unit,
            self.leadtime_dim,
            self.clim_period,
            self.period_dim,
            self.periods_requested,
        )


@dataclass
class ProfileData:
    s: Settings
    context: ProfileContext
    an: xr.Dataset
    metrics: dict[str, xr.Dataset]
    fields: dict[str, xr.Dataset]
    members: dict[str, xr.Dataset]
    clim_time_range: tuple[str, str]


@dataclass
class ComparisonStyle:
    labels: dict[Path, str]
    colors: dict
    linestyles: dict[str, str]
    descriptions: dict[str, str]


@dataclass
class VariableGroup:
    context: ProfileContext
    metrics: dict[str, xr.Dataset]
    variant: str
    improvement_unit: str | None

# ==========================================================
# Configuration helpers
# ==========================================================

def get_profile_kwargs() -> tuple[dict, dict, dict]:
    plot_kwargs = {
        "plot_title": PLOT_TITLE,
        "label_size": LABEL_SIZE,
        "legend_ncol": LEGEND_NCOL,
        "legend_size": LEGEND_SIZE,
        "tick_size": TICK_SIZE,
        "title_size": TITLE_SIZE,
        "title_strftime": TITLE_STRFTIME,
        "dpi": DPI,
        "figsize": FIGSIZE,
        "legend_separate": PLOT_LEGEND_SEPARATE,
        "metric_agg_mode": METRIC_AGG_MODE,
        "variable_name_type": VARIABLE_NAME_TYPE,
    }

    profile_kwargs = {
        **plot_kwargs,
        # Physical ensemble
        "realization_dim": "realization",
        "physical_spread": PHYSICAL_SPREAD if PLOT_PHYSICAL_SPREAD else None,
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
        # Common styling
        "profile_band_bounds": PROFILE_BAND_BOUNDS,
        "profile_band_alpha": PROFILE_BAND_ALPHA,
        "profile_linewidth": PROFILE_LINEWIDTH,
    }

    combined_profile_kwargs = {
        **profile_kwargs,
        "profile_markers": True,
    }

    return plot_kwargs, profile_kwargs, combined_profile_kwargs


def get_comparison_style(settings: Sequence[Settings]) -> ComparisonStyle:
    if COMPARISON_LABELS is None:
        fields = {
            name: short
            for name, short in COMPARISON_LABEL_FIELDS.items()
            if len({str(getattr(s, name)) for s in settings}) > 1
        }
        descriptions = []
        for s in settings:
            parts = []
            for name, short in fields.items():
                value = getattr(s, name)
                if value is False:
                    continue
                if value is True:
                    parts.append(short or name)
                else:
                    parts.append(f"{short}={value}" if short else str(value))

            n = COMPARISON_LABEL_FIELDS_PER_LINE
            if n < 1:
                raise ValueError("COMPARISON_LABEL_FIELDS_PER_LINE must be positive.")
            descriptions.append(
                "\n".join(
                    ", ".join(parts[i:i + n])
                    for i in range(0, len(parts), n)
                ) or "Default"
            )
    else:
        descriptions = list(COMPARISON_LABELS)

    if len(settings) != len(descriptions):
        raise ValueError("Number of experiments and labels differ.")
    if len(set(descriptions)) != len(descriptions):
        raise ValueError("Comparison labels are not unique.")

    labels = (
        [str(i) for i in range(1, len(settings) + 1)]
        if COMPARISON_LABEL_USE_INDEX
        else descriptions
    )
    if set(labels) & {"fc", "clim-fc", "mlfc"}:
        raise ValueError("Experiment labels cannot be reserved model names.")

    descriptions_by_index = (
        dict(zip(labels, descriptions, strict=True))
        if COMPARISON_LABEL_USE_INDEX else {}
    )
    colors = plt.get_cmap("tab20").resampled(len(labels))
    comparison_colors = (
        COMPARISON_COLORS
        if COMPARISON_COLORS is not None
        else {
            **{model: MODEL_COLORS[model] for model in ("fc", "clim-fc")},
            **{label: colors(i) for i, label in enumerate(labels)},
        }
    )
    return ComparisonStyle(
        labels={s.exp_dir: label for s, label in zip(settings, labels, strict=True)},
        colors=comparison_colors,
        linestyles={
            model: "--" if model in {"fc", "clim-fc"} else "-"
            for model in comparison_colors
        },
        descriptions=descriptions_by_index,
    )


def get_requested_periods(clim_period: ClimPeriod) -> tuple[str, ...]:
    if PERIODS_REQUESTED is not None:
        if not PERIODS_REQUESTED:
            raise ValueError("PERIODS_REQUESTED cannot be empty.")
        return tuple(PERIODS_REQUESTED)

    need_individual_periods = any((
        PLOT_INDIVIDUAL_CLIMATOLOGICAL_PROFILES,
        PLOT_COMBINED_VARIABLE_CLIMATOLOGICAL_PROFILES,
        PLOT_COMBINED_EXPERIMENT_CLIMATOLOGICAL_PROFILES,
    ))
    periods = ["all"]
    if need_individual_periods:
        if clim_period != ClimPeriod.MONTH:
            raise ValueError(
                f"Automatic period selection not implemented for {clim_period}. "
                "Set PERIODS_REQUESTED explicitly."
            )
        periods.extend(f"{month:02d}" for month in range(1, 13))

    return tuple(periods)

# ==========================================================
# Evaluation timestamp selection
# ==========================================================

def filter_evaluation_times(
    times: pd.DatetimeIndex,
    time_range: tuple[str, str] | None,
) -> pd.DatetimeIndex:
    if time_range is None:
        return times

    start, end = map(pd.Timestamp, time_range)
    if end < start:
        raise ValueError(f"Invalid time range: {time_range}")

    # Date-only end bounds include the whole day, like xarray time slicing.
    if len(time_range[1]) == 10:
        return times[(times >= start) & (times < end + pd.Timedelta(days=1))]

    return times[(times >= start) & (times <= end)]


def get_evaluation_times(s: Settings) -> pd.DatetimeIndex | None:
    if INFERENCE_PERIOD is None:
        paths = [getattr(s, f"output_mlfc_{split}") for split in SPLIT_RANGE]
        inference_range = None
    else:
        try:
            inference_range, path = resolve_inference_selection(
                s,
                INFERENCE_PERIOD,
                INFERENCE_PERIOD,
            )
        except FileNotFoundError as err:
            print(f"Skipping incomplete experiment {s.output_name}: {err}")
            return None
        if path is None:
            raise RuntimeError("Inference selection did not resolve a prediction store.")
        paths = [path]

    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        print(
            f"Skipping incomplete experiment {s.output_name}: "
            f"missing {', '.join(missing)}"
        )
        return None

    available_times: pd.DatetimeIndex | None = None
    for path in paths:
        with xr.open_zarr(path, consolidated=False) as ds:
            split_times = pd.DatetimeIndex(ds.indexes["time"])

        if not split_times.is_unique or split_times.hasnans:
            raise ValueError(f"Invalid evaluation timestamps in {path}.")

        if available_times is not None:
            overlap = available_times.intersection(split_times)
            if len(overlap):
                raise ValueError(f"Overlapping corrected forecast timestamps in {path}.")
            available_times = available_times.union(split_times)
        else:
            available_times = split_times

    if available_times is None:
        raise ValueError("No corrected forecast stores selected.")

    available_times = filter_evaluation_times(available_times, inference_range)
    available_times = filter_evaluation_times(available_times, TIME_RANGE)
    if available_times.empty:
        raise ValueError(f"No evaluation timestamps for {s.output_name} in the requested range.")

    return available_times.sort_values()


def get_common_evaluation_times(
    settings: Sequence[Settings],
) -> tuple[list[Settings], pd.DatetimeIndex | None]:
    if INFERENCE_PERIOD is None and (
        not SPLIT_RANGE
        or len(set(SPLIT_RANGE)) != len(SPLIT_RANGE)
        or not set(SPLIT_RANGE) <= {"train", "val", "test"}
    ):
        raise ValueError(f"Invalid split range: {SPLIT_RANGE}")

    available_settings = []
    common_times = None
    for s in settings:
        times = get_evaluation_times(s)
        if times is None:
            continue
        available_settings.append(s)
        common_times = times if common_times is None else common_times.intersection(times)

    if not available_settings:
        return [], None

    if common_times is None or common_times.empty:
        raise ValueError("No common evaluation timestamps across experiments.")

    common_times = common_times.sort_values()
    print(
        f"Common evaluation period: {common_times[0]} to {common_times[-1]} "
        f"({len(common_times)} samples)"
    )
    return available_settings, common_times

# ==========================================================
# Profile calculation
# ==========================================================

def calculate_profile_metrics(
    s: Settings,
    datasets: MetricDatasets,
    *,
    metrics: Sequence[str],
    context: ProfileContext,
) -> tuple[dict[str, xr.Dataset], dict[str, xr.Dataset], dict[str, xr.Dataset]]:
    """Keep both aggregated profiles and the local fields used for improvement."""
    deterministic_metrics = [metric for metric in metrics if is_deterministic(metric)]
    probabilistic_metrics = [metric for metric in metrics if is_probabilistic(metric)]

    metrics_by_model: dict[str, xr.Dataset] = {}
    metric_fields_by_model: dict[str, xr.Dataset] = {}
    members_by_model: dict[str, xr.Dataset] = {}

    leadtime_windows = s.seasonal_leadtime_windows
    if LEADTIME_AGG_MODE != "single":
        leadtime_windows = {
            name: leads for name, leads in (leadtime_windows or {}).items()
            if set(leads) <= set(context.leadtimes)
        }
        if not leadtime_windows:
            raise ValueError("No complete seasonal window in selected leadtimes.")

    for model, ds in datasets.models.items():
        print(f"Get {model} profile metrics")
        metric_kwargs = {
            "an": datasets.an,
            "fc": ds,
            "var": s.var_fc,
            "leadtime_windows": leadtime_windows,
            "an_clim": datasets.an_clim,
            "fc_clim": datasets.climatologies[model],
            "metric_agg_mode": METRIC_AGG_MODE,
            "leadtime_agg_mode": LEADTIME_AGG_MODE,
            "leadtime_agg_coord": context.leadtime_dim,
            "clim_period": context.clim_period,
            "period_reference": PERIOD_REFERENCE,
            "period_dim": context.period_dim,
            "periods_requested": context.periods_requested,
            "leadtime_unit": context.leadtime_unit,
        }

        metric_parts = []
        field_parts = []
        for selected_metrics, realization_agg in (
            (deterministic_metrics, True),
            (probabilistic_metrics, False),
        ):
            if not selected_metrics:
                continue
            profile_part, field_part = get_scalar_metrics(
                metrics=selected_metrics,
                realization_agg=realization_agg,
                **metric_kwargs,
            )
            metric_parts.append(profile_part)
            field_parts.append(field_part)

        if metric_parts:
            metrics_by_model[model] = xr.merge(metric_parts)
            metric_fields_by_model[model] = xr.merge(field_parts)

        if (
            (PLOT_PHYSICAL_MEMBERS or PLOT_PHYSICAL_SPREAD)
            and deterministic_metrics
            and datasets.realization_dim is not None
            and datasets.realization_dim in ds.dims
        ):
            members_by_model[model], _ = get_scalar_metrics(
                metrics=deterministic_metrics,
                realization_agg=False,
                **metric_kwargs,
            )
            if "neural_member" in members_by_model[model].dims:
                members_by_model[model] = members_by_model[model].mean(
                    "neural_member", skipna=True, keep_attrs=True,
                )

    if MATERIALIZE_ONCE:
        with ProgressBar():
            metrics_by_model = {
                model: ds.compute() for model, ds in metrics_by_model.items()
            }
            metric_fields_by_model = {
                model: ds.compute() for model, ds in metric_fields_by_model.items()
            }
            members_by_model = {
                model: ds.compute() for model, ds in members_by_model.items()
            }

    return metrics_by_model, metric_fields_by_model, members_by_model


def prepare_profiles(
    s: Settings,
    *,
    common_times: pd.DatetimeIndex,
    metrics: Sequence[str],
    models: Sequence[ModelName],
) -> ProfileData:
    clim_period = s.clim_period if CLIM_PERIOD is None else CLIM_PERIOD
    clim_period = ClimPeriod(clim_period)
    if PERIOD_REFERENCE == "valid" and LEADTIME_AGG_MODE == "aggregated":
        raise ValueError(
            "Valid-time grouping requires 'single' or 'seasonal_window' leadtime aggregation."
        )
    if LEADTIME_AGG_MODE != "single" and not s.seasonal_leadtime_windows:
        raise ValueError(f"No seasonal leadtime windows for {s.output_name}.")

    # Keep date-only display ranges for the existing renderer and filenames.
    valid_time_range = (
        common_times[0].strftime("%Y-%m-%d"),
        common_times[-1].strftime("%Y-%m-%d"),
    )
    # The inference selector validates the full store interval; the explicit
    # common timestamp index then restricts all datasets to the same samples.
    loading_time_range = (
        INFERENCE_PERIOD if INFERENCE_PERIOD is not None else valid_time_range
    )
    datasets = prepare_metric_datasets(
        s,
        time_range=loading_time_range,
        clim_time_range=CLIM_TIME_RANGE,
        inference_period=INFERENCE_PERIOD,
        leadtimes=LEADTIMES,
        lat_range=LAT_RANGE,
        lon_range=LON_RANGE,
        clim_period=clim_period,
        clim_rolling_window=CLIM_ROLLING_WINDOW,
        interpolate=INTERPOLATE,
        build_analysis=BUILD_ANALYSIS,
        recalculate_climatology=RECALCULATE_CLIMATOLOGY,
        models=models,
        evaluation_times=common_times,
        align_to_mlfc=True,
    )
    context = ProfileContext(
        time_range=valid_time_range,
        lat_range=tuple(datasets.lat_range) if datasets.lat_range is not None else None,
        lon_range=tuple(datasets.lon_range) if datasets.lon_range is not None else None,
        leadtimes=tuple(datasets.leadtimes),
        leadtime_unit=datasets.leadtime_unit,
        leadtime_dim=(
            datasets.leadtime_dim if LEADTIME_AGG_MODE == "single" else "leadtime_seasonal"
        ),
        clim_period=clim_period,
        period_dim=f"{PERIOD_REFERENCE}_{clim_period.value}",
        periods_requested=get_requested_periods(clim_period),
    )

    metrics_by_model, fields_by_model, members_by_model = calculate_profile_metrics(
        s,
        datasets,
        metrics=metrics,
        context=context,
    )
    return ProfileData(
        s=s,
        context=context,
        an=datasets.an,
        metrics=metrics_by_model,
        fields=fields_by_model,
        members=members_by_model,
        clim_time_range=datasets.clim_time_range,
    )


def get_available_periods(
    reference: xr.Dataset,
    context: ProfileContext,
) -> list[str]:
    return [
        str(value)
        for value in reference[context.period_dim].values
        if str(value) in context.periods_requested
    ]

# ==========================================================
# Individual experiment profiles
# ==========================================================

def plot_individual_profiles(
    data: ProfileData,
    profile_kwargs: dict,
) -> int:
    if not data.metrics:
        return 0

    s = data.s
    context = data.context
    an = data.an
    metrics_by_model = data.metrics
    comparison_source_by_model = data.fields
    members_by_model = data.members
    period_dim = context.period_dim
    leadtime_agg_coord = context.leadtime_dim
    reference_ds = next(iter(metrics_by_model.values()))
    available_periods = get_available_periods(reference_ds, context)
    leadtime_profile_periods = available_periods if PLOT_INDIVIDUAL_LEADTIME_PROFILES else []
    climatological_profile_leadtimes = (
        get_climatological_profile_leadtimes(
            reference_ds,
            leadtime_dim=leadtime_agg_coord,
            wanted_leadtimes=WANTED_CLIMATOLOGICAL_PROFILE_LEADTIMES,
        )
        if PLOT_INDIVIDUAL_CLIMATOLOGICAL_PROFILES else []
    )
    n = 0

    if (
        PLOT_INDIVIDUAL_LEADTIME_PROFILES
        or PLOT_INDIVIDUAL_CLIMATOLOGICAL_PROFILES
    ):

        # ==================================================
        # Absolute profiles
        # ==================================================

        available_models = tuple(
            model
            for model in PLOT_MODELS
            if model in metrics_by_model
        )
        available_metrics = [
            metric
            for metric in METRICS
            if (
                available_models
                and metric != "rank_histogram"
                and all(
                    metric
                    in metrics_by_model[
                        model
                    ]
                    for model
                    in available_models
                )
            )
        ]

        print(
            f"Plotting absolute metric profiles "
            f"{available_metrics} "
            f"for periods {available_periods} "
            f"for exp {s.output_name}"
        )

        for metric in available_metrics:

            das = [
                metrics_by_model[
                    model
                ][metric]
                for model
                in available_models
            ]

            das_member = []

            for model in available_models:
                member_ds = (
                    members_by_model.get(
                        model
                    )
                )

                if (
                    member_ds is not None
                    and metric in member_ds
                ):
                    das_member.append(
                        member_ds[metric]
                    )

                else:
                    das_member.append(None)

            # Improvement overlay in absolute plots
            difference_da = None

            if (
                PLOT_LEADTIME_DIFFERENCE
                and leadtime_profile_periods
                and {"fc", "mlfc"} <= set(available_models)
            ):
                improvements = get_aggregated_metric_improvements(
                    comparison_source_by_model["fc"],
                    comparison_source_by_model["mlfc"],
                    metric=metric,
                    baseline_model="fc",
                    target_model="mlfc",
                    an=an,
                    metric_agg_mode=METRIC_AGG_MODE,
                    improvement_agg_mode=IMPROVEMENT_AGG_MODE,
                    improvement_statistics=("value",),
                )

                difference_da = next(
                    (
                        da.rename(name)
                        for name, da in improvements.items()
                        if get_improvement_variant(name) == LEADTIME_DIFFERENCE_MODE
                    ),
                    None,
                )

            for period_value in leadtime_profile_periods:

                common_path = (
                    Path("profiles")
                    / "absolute"
                    / safe_label(period_dim)
                    / safe_label(
                        period_value
                    )
                    / (
                        f"time_"
                        f"{safe_label(context.time_range)}"
                        f"_lat_"
                        f"{safe_label(context.lat_range)}"
                        f"_lon_"
                        f"{safe_label(context.lon_range)}"
                    )
                    / metric
                    / METRIC_AGG_MODE
                    / IMPROVEMENT_AGG_MODE
                )

                difference_suffix = (
                    f"_{LEADTIME_DIFFERENCE_MODE}"
                    if difference_da is not None
                    else ""
                )

                filename = (
                    f"{s.var_fc}_"
                    f"{metric}_"
                    f"{LEADTIME_AGG_MODE}lt"
                    f"{difference_suffix}.png"
                )

                out_file = (
                    s.plot_dir
                    / common_path
                    / filename
                )

                if (
                    out_file.exists()
                    and not REGENERATE_PLOTS
                ):
                    continue

                print(f"Saving profile {out_file}")

                plot_metric_profile(
                    das=das,
                    var=s.var_fc,
                    metric=metric,
                    select_value=period_value,
                    models=available_models,
                    labels=tuple(
                        MODEL_LABELS.get(model, model)
                        for model in available_models
                    ),
                    model_colors=MODEL_COLORS,
                    model_linestyles=MODEL_LINESTYLES,
                    out_file=out_file,
                    time_range=context.time_range,
                    das_member=das_member,
                    profile_dim=leadtime_agg_coord,
                    profile_label=context.leadtime_label,
                    select_dim=period_dim,
                    select_unit=context.clim_period.value,
                    plot_single_members=PLOT_PHYSICAL_MEMBERS,
                    plot_legend=PLOT_LEGEND,
                    ylim=get_profile_ylim(
                        PROFILE_YLIMS,
                        metric,
                        variant="absolute",
                    ),
                    difference_da=difference_da,
                    difference_color=LEADTIME_DIFFERENCE_COLOR,
                    difference_linestyle=LEADTIME_DIFFERENCE_LINESTYLE,
                    difference_linewidth=LEADTIME_DIFFERENCE_LINEWIDTH,
                    difference_ylim=get_profile_ylim(
                        PROFILE_YLIMS,
                        metric,
                        variant=LEADTIME_DIFFERENCE_MODE,
                    ),
                    **profile_kwargs,
                )

                n += 1

            # ----------------------------------------------
            # Climatological-period profile
            # ----------------------------------------------

            if PLOT_INDIVIDUAL_CLIMATOLOGICAL_PROFILES:
                climatological_das = [
                    prepare_climatological_profile_da(
                        da,
                        period_dim=period_dim,
                        clim_period=context.clim_period,
                    )
                    for da in das
                ]

                climatological_das_member = [
                    prepare_climatological_profile_da(
                        da,
                        period_dim=period_dim,
                        clim_period=context.clim_period,
                    )
                    for da in das_member
                ]

                leadtime_groups = (
                    [climatological_profile_leadtimes]
                    if COMBINE_CLIMATOLOGICAL_PROFILE_LEADTIMES
                    else [
                        [lead_value]
                        for lead_value in climatological_profile_leadtimes
                    ]
                )

                for lead_values in leadtime_groups:
                    if not lead_values:
                        continue

                    combined = len(lead_values) > 1

                    leadtime_label = (
                        "all_leadtimes"
                        if combined
                        else f"leadtime_{safe_label(lead_values[0])}"
                    )

                    common_path = (
                        Path("profiles")
                        / "climatology"
                        / "absolute"
                        / leadtime_label
                        / (
                            f"time_"
                            f"{safe_label(context.time_range)}"
                            f"_lat_"
                            f"{safe_label(context.lat_range)}"
                            f"_lon_"
                            f"{safe_label(context.lon_range)}"
                        )
                        / metric
                        / METRIC_AGG_MODE
                        / IMPROVEMENT_AGG_MODE
                    )

                    filename = (
                        f"{s.var_fc}_"
                        f"{metric}_"
                        f"{safe_label(period_dim)}_"
                        f"{leadtime_label}.png"
                    )

                    out_file = (
                        s.plot_dir
                        / common_path
                        / filename
                    )

                    if (
                        out_file.exists()
                        and not REGENERATE_PLOTS
                    ):
                        continue

                    print(f"Saving climatological profile {out_file}")

                    plot_das = climatological_das
                    plot_models_current = available_models
                    plot_labels_current = tuple(
                        MODEL_LABELS.get(model, model)
                        for model in available_models
                    )
                    plot_das_member = climatological_das_member
                    plot_colors = MODEL_COLORS
                    plot_linestyles = MODEL_LINESTYLES
                    plot_select_dim = leadtime_agg_coord
                    plot_select_value = lead_values[0]
                    plot_select_unit = context.leadtime_unit.value

                    if combined:
                        (
                            plot_das,
                            plot_models_current,
                            plot_labels_current,
                            plot_das_member,
                            plot_colors,
                            plot_linestyles,
                        ) = expand_climatological_leadtimes(
                            climatological_das,
                            available_models,
                            lead_values,
                            leadtime_dim=leadtime_agg_coord,
                            leadtime_unit=context.leadtime_unit.value,
                            color_mode=CLIMATOLOGICAL_LEADTIME_COLORS,
                            labels=plot_labels_current,
                            das_member=climatological_das_member,
                            model_colors=MODEL_COLORS,
                            model_linestyles=(
                                CLIMATOLOGICAL_MODEL_LINESTYLES
                                if CLIMATOLOGICAL_LEADTIME_COLORS == "colors"
                                else MODEL_LINESTYLES
                            ),
                        )

                        plot_select_dim = None
                        plot_select_value = "all"
                        plot_select_unit = None

                    plot_metric_profile(
                        das=plot_das,
                        var=s.var_fc,
                        metric=metric,
                        models=plot_models_current,
                        labels=plot_labels_current,
                        out_file=out_file,
                        time_range=context.time_range,
                        das_member=plot_das_member,
                        profile_dim=period_dim,
                        profile_label=context.period_label,
                        select_dim=plot_select_dim,
                        select_value=plot_select_value,
                        select_unit=plot_select_unit,
                        plot_single_members=PLOT_PHYSICAL_MEMBERS,
                        plot_legend=PLOT_LEGEND,
                        model_colors=plot_colors,
                        model_linestyles=plot_linestyles,
                        ylim=get_profile_ylim(
                            PROFILE_YLIMS,
                            metric,
                            variant="absolute",
                        ),
                        **profile_kwargs,
                    )

                    n += 1

        # ==================================================
        # Model-comparison profiles
        # ==================================================

        for (
            baseline_model,
            target_model,
        ) in MODEL_COMPARISONS:

            if (
                baseline_model
                not in metrics_by_model
            ):
                continue

            if (
                target_model
                not in metrics_by_model
            ):
                continue

            baseline_ds = comparison_source_by_model[baseline_model]
            target_ds = comparison_source_by_model[target_model]

            comparison_metrics = [
                metric
                for metric in METRICS
                if (
                    metric != "rank_histogram"
                    and metric in baseline_ds
                    and metric in target_ds
                )
            ]

            for metric in comparison_metrics:

                improvements = get_aggregated_metric_improvements(
                    baseline_ds,
                    target_ds,
                    metric=metric,
                    baseline_model=baseline_model,
                    target_model=target_model,
                    an=an,
                    metric_agg_mode=METRIC_AGG_MODE,
                    improvement_agg_mode=IMPROVEMENT_AGG_MODE,
                    improvement_statistics=IMPROVEMENT_STATISTICS,
                )

                for comparison_model, comparison_da in improvements.items():

                    (
                        variant,
                        improvement_unit,
                        comparison_label,
                    ) = get_comparison_plot_meta(
                        baseline_model,
                        target_model,
                        comparison_model,
                        COMPARISON_LABELS_MAP,
                    )

                    for period_value in leadtime_profile_periods:

                        common_path = (
                            Path("profiles")
                            / "comparisons"
                            / safe_label(
                                comparison_model
                            )
                            / safe_label(period_dim)
                            / safe_label(
                                period_value
                            )
                            / (
                                f"time_"
                                f"{safe_label(context.time_range)}"
                                f"_lat_"
                                f"{safe_label(context.lat_range)}"
                                f"_lon_"
                                f"{safe_label(context.lon_range)}"
                            )
                            / metric
                            / METRIC_AGG_MODE
                            / IMPROVEMENT_AGG_MODE
                        )

                        filename = (
                            f"{s.var_fc}_"
                            f"{metric}_"
                            f"{safe_label(comparison_model)}_"
                            f"{LEADTIME_AGG_MODE}lt.png"
                        )

                        out_file = (
                            s.plot_dir
                            / common_path
                            / filename
                        )

                        if (
                            out_file.exists()
                            and not REGENERATE_PLOTS
                        ):
                            continue

                        print(f"Saving comparison profile {out_file}")

                        plot_metric_profile(
                            das=[
                                comparison_da
                            ],
                            var=s.var_fc,
                            metric=metric,
                            models=(
                                comparison_model,
                            ),
                            labels=(comparison_label,),
                            out_file=out_file,
                            time_range=context.time_range,
                            das_member=[None],
                            profile_dim=leadtime_agg_coord,
                            profile_label=context.leadtime_label,
                            select_value=period_value,
                            select_dim=period_dim,
                            select_unit=context.clim_period.value,
                            plot_single_members=False,
                            plot_legend=PLOT_LEGEND,
                            improvement_unit=improvement_unit,
                            ylim=get_profile_ylim(
                                PROFILE_YLIMS,
                                metric,
                                variant=variant,
                            ),
                            **profile_kwargs,
                        )

                        n += 1

                    # --------------------------------------
                    # Climatological-period profile
                    # --------------------------------------

                    if PLOT_INDIVIDUAL_CLIMATOLOGICAL_PROFILES:
                        climatological_comparison_da = (
                            prepare_climatological_profile_da(
                                comparison_da,
                                period_dim=period_dim,
                                clim_period=context.clim_period,
                            )
                        )

                        leadtime_groups = (
                            [climatological_profile_leadtimes]
                            if COMBINE_CLIMATOLOGICAL_PROFILE_LEADTIMES
                            else [
                                [lead_value]
                                for lead_value in climatological_profile_leadtimes
                            ]
                        )

                        for lead_values in leadtime_groups:
                            if not lead_values:
                                continue

                            combined = len(lead_values) > 1

                            leadtime_label = (
                                "all_leadtimes"
                                if combined
                                else f"leadtime_{safe_label(lead_values[0])}"
                            )

                            common_path = (
                                Path("profiles")
                                / "climatology"
                                / "comparisons"
                                / safe_label(
                                    comparison_model
                                )
                                / leadtime_label
                                / (
                                    f"time_"
                                    f"{safe_label(context.time_range)}"
                                    f"_lat_"
                                    f"{safe_label(context.lat_range)}"
                                    f"_lon_"
                                    f"{safe_label(context.lon_range)}"
                                )
                                / metric
                                / METRIC_AGG_MODE
                                / IMPROVEMENT_AGG_MODE
                            )

                            filename = (
                                f"{s.var_fc}_"
                                f"{metric}_"
                                f"{safe_label(comparison_model)}_"
                                f"{safe_label(period_dim)}_"
                                f"{leadtime_label}.png"
                            )

                            out_file = (
                                s.plot_dir
                                / common_path
                                / filename
                            )

                            if (
                                out_file.exists()
                                and not REGENERATE_PLOTS
                            ):
                                continue

                            print(f"Saving climatological comparison profile {out_file}")

                            plot_das = [
                                climatological_comparison_da
                            ]
                            plot_models_current = (
                                comparison_model,
                            )
                            plot_labels_current = (comparison_label,)
                            plot_colors = None
                            plot_linestyles = None
                            plot_select_dim = leadtime_agg_coord
                            plot_select_value = lead_values[0]
                            plot_select_unit = context.leadtime_unit.value

                            if combined:
                                (
                                    plot_das,
                                    plot_models_current,
                                    plot_labels_current,
                                    _,
                                    plot_colors,
                                    plot_linestyles,
                                ) = expand_climatological_leadtimes(
                                    plot_das,
                                    plot_models_current,
                                    lead_values,
                                    leadtime_dim=leadtime_agg_coord,
                                    leadtime_unit=context.leadtime_unit.value,
                                    color_mode=CLIMATOLOGICAL_LEADTIME_COLORS,
                                    labels=plot_labels_current,
                                )

                                plot_select_dim = None
                                plot_select_value = "all"
                                plot_select_unit = None


                            plot_metric_profile(
                                das=plot_das,
                                var=s.var_fc,
                                metric=metric,
                                models=plot_models_current,
                                labels=plot_labels_current,
                                out_file=out_file,
                                time_range=context.time_range,
                                das_member=[None] * len(plot_das),
                                profile_dim=period_dim,
                                profile_label=context.period_label,
                                select_dim=plot_select_dim,
                                select_value=plot_select_value,
                                select_unit=plot_select_unit,
                                plot_single_members=False,
                                plot_legend=PLOT_LEGEND,
                                improvement_unit=improvement_unit,
                                model_colors=plot_colors,
                                model_linestyles=plot_linestyles,
                                ylim=get_profile_ylim(
                                    PROFILE_YLIMS,
                                    metric,
                                    variant=variant,
                                ),
                                **profile_kwargs,
                            )

                            n += 1

    return n

# ==========================================================
# Combined-variable data collection
# ==========================================================

def accumulate_combined_variables(
    data: ProfileData,
    groups: dict[tuple, VariableGroup],
) -> None:
    s = data.s
    context = data.context
    metrics_by_model = data.metrics
    comparison_source_by_model = data.fields
    an = data.an

    combined_variable_metrics = None
    combined_variable_variant = "absolute"
    combined_variable_improvement_unit = None

    if COMBINED_VARIABLE_SOURCE in metrics_by_model:
        combined_variable_metrics = metrics_by_model[
            COMBINED_VARIABLE_SOURCE
        ]

    elif COMBINED_VARIABLE_SOURCE.startswith("mlfc-fc-"):
        requested_variant = COMBINED_VARIABLE_SOURCE.removeprefix(
            "mlfc-fc-"
        )

        if requested_variant not in IMPROVEMENT_UNITS:
            raise ValueError(
                "Unsupported combined-variable improvement "
                f"variant {requested_variant!r}."
            )

        if {"fc", "mlfc"} <= comparison_source_by_model.keys():
            combined_variable_parts = {}

            for metric in METRICS:
                if (
                    metric == "rank_histogram"
                    or metric not in comparison_source_by_model["fc"]
                    or metric not in comparison_source_by_model["mlfc"]
                ):
                    continue

                improvements = get_aggregated_metric_improvements(
                    comparison_source_by_model["fc"],
                    comparison_source_by_model["mlfc"],
                    metric=metric,
                    baseline_model="fc",
                    target_model="mlfc",
                    an=an,
                    metric_agg_mode=METRIC_AGG_MODE,
                    improvement_agg_mode=IMPROVEMENT_AGG_MODE,
                    improvement_statistics=IMPROVEMENT_STATISTICS,
                )

                matching = [
                    da
                    for name, da in improvements.items()
                    if get_improvement_variant(name) == requested_variant
                ]

                if matching:
                    combined_variable_parts[metric] = (
                        matching[0]
                    )

            if combined_variable_parts:
                combined_variable_metrics = xr.Dataset(
                    combined_variable_parts
                )
                combined_variable_variant = requested_variant
                combined_variable_improvement_unit = (
                    IMPROVEMENT_UNITS[requested_variant]
                )

    else:
        raise ValueError(
            "Unsupported combined_variable_source="
            f"{COMBINED_VARIABLE_SOURCE!r}. Expected a raw model "
            '("fc", "mlfc", "clim-fc") or one of '
            '"mlfc-fc-difference", "mlfc-fc-percentage", '
            '"mlfc-fc-normalized",  "mlfc-fc-improved_percentage".'
        )


    if combined_variable_metrics is None:
        return

    key = (
        s.region_name,
        context.group_key(),
        combined_variable_variant,
        combined_variable_improvement_unit,
    )
    if key not in groups:
        groups[key] = VariableGroup(
            context=context,
            metrics={},
            variant=combined_variable_variant,
            improvement_unit=combined_variable_improvement_unit,
        )

    group = groups[key]
    if s.var_fc in group.metrics:
        raise ValueError(
            f"Multiple matching experiments for variable {s.var_fc!r}. "
            "Select one experiment per variable for combined-variable profiles."
        )
    group.metrics[s.var_fc] = combined_variable_metrics

# ==========================================================
# Combined-variable profiles
# ==========================================================

def plot_combined_variable_profiles(
    groups: dict[tuple, VariableGroup],
    combined_profile_kwargs: dict,
) -> int:
    n = 0
    for group in groups.values():
        context = group.context
        metrics_by_variable = group.metrics
        if not metrics_by_variable:
            continue

        variables_current = tuple(
            var
            for var in (VARIABLES if VARIABLES is not None else metrics_by_variable)
            if var in metrics_by_variable
        )
        if not variables_current:
            continue

        period_dim = context.period_dim
        leadtime_agg_coord = context.leadtime_dim
        combined_variable_variant = group.variant
        combined_variable_improvement_unit = group.improvement_unit
        reference_ds = metrics_by_variable[variables_current[0]]
        available_periods = get_available_periods(reference_ds, context)

        available_metrics = [
            metric
            for metric in METRICS
            if (
                metric != "rank_histogram"
                and all(
                    metric in metrics_by_variable[var]
                    for var in variables_current
                )
            )
        ]

        for metric in available_metrics:

            das = [
                metrics_by_variable[var][metric]
                for var in variables_current
            ]

            labels = tuple(
                VARIABLE_LABELS.get(var, var)
                for var in variables_current
            )

            colors = {
                var: VARIABLE_COLORS[var]
                for var in variables_current
                if var in VARIABLE_COLORS
            }

            # ----------------------------------------------
            # Lead-time profile
            # ----------------------------------------------

            if PLOT_COMBINED_VARIABLE_LEADTIME_PROFILES:

                for period_value in available_periods:

                    common_path = (
                        Path("profiles")
                        / COMBINED_VARIABLE_PLOT_FOLDER
                        / safe_label(COMBINED_VARIABLE_SOURCE)
                        / safe_label(period_dim)
                        / safe_label(period_value)
                        / (
                            f"time_"
                            f"{safe_label(context.time_range)}"
                            f"_lat_"
                            f"{safe_label(context.lat_range)}"
                            f"_lon_"
                            f"{safe_label(context.lon_range)}"
                        )
                        / metric
                        / METRIC_AGG_MODE
                        / IMPROVEMENT_AGG_MODE
                    )

                    filename = (
                        f"all_variables_"
                        f"{COMBINED_VARIABLE_SOURCE}_"
                        f"{metric}_"
                        f"{LEADTIME_AGG_MODE}lt.png"
                    )

                    out_file = (
                        COMMON_PLOT_DIR
                        / common_path
                        / filename
                    )

                    if (
                        out_file.exists()
                        and not REGENERATE_PLOTS
                    ):
                        continue

                    print(f"Saving combined-variable lead-time profile {out_file}")

                    plot_metric_profile(
                        das=das,
                        var=variables_current[0],
                        metric=metric,
                        models=variables_current,
                        labels=labels,
                        out_file=out_file,
                        time_range=context.time_range,
                        das_member=[None] * len(das),
                        profile_dim=leadtime_agg_coord,
                        profile_label=context.leadtime_label,
                        select_value=period_value,
                        select_dim=period_dim,
                        select_unit=context.clim_period.value,
                        plot_single_members=False,
                        plot_legend=COMBINED_VARIABLE_PLOT_LEGEND,
                        improvement_unit=combined_variable_improvement_unit,
                        model_colors=colors,
                        ylim=get_profile_ylim(
                            PROFILE_YLIMS,
                            metric,
                            variant=combined_variable_variant,
                        ),
                        **combined_profile_kwargs,
                    )

                    n += 1

            # ----------------------------------------------
            # Climatological-period profile
            # ----------------------------------------------

            if PLOT_COMBINED_VARIABLE_CLIMATOLOGICAL_PROFILES:

                climatological_das = [
                    prepare_climatological_profile_da(
                        da,
                        period_dim=period_dim,
                        clim_period=context.clim_period,
                    )
                    for da in das
                ]

                climatological_leadtimes = (
                    get_climatological_profile_leadtimes(
                        reference_ds,
                        leadtime_dim=leadtime_agg_coord,
                        wanted_leadtimes=(
                            COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIMES
                        ),
                    )
                )

                leadtime_groups = (
                    [climatological_leadtimes]
                    if COMBINE_COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIMES
                    else [
                        [lead_value]
                        for lead_value in climatological_leadtimes
                    ]
                )

                for lead_values in leadtime_groups:

                    if not lead_values:
                        continue

                    combined = len(lead_values) > 1

                    leadtime_label = (
                        "all_leadtimes"
                        if combined
                        else f"leadtime_{safe_label(lead_values[0])}"
                    )

                    plot_das = climatological_das
                    plot_models_current = variables_current
                    plot_labels_current = labels
                    plot_colors = colors
                    plot_linestyles = None
                    plot_select_dim = leadtime_agg_coord
                    plot_select_value = lead_values[0]
                    plot_select_unit = context.leadtime_unit.value

                    if combined:
                        (
                            plot_das,
                            plot_models_current,
                            plot_labels_current,
                            _,
                            plot_colors,
                            plot_linestyles,
                        ) = expand_climatological_leadtimes(
                            climatological_das,
                            variables_current,
                            lead_values,
                            leadtime_dim=leadtime_agg_coord,
                            leadtime_unit=context.leadtime_unit.value,
                            color_mode=COMBINED_VARIABLE_CLIMATOLOGICAL_LEADTIME_COLORS,
                            labels=labels,
                            model_colors=colors,
                        )

                        plot_select_dim = None
                        plot_select_value = "all"
                        plot_select_unit = None

                    common_path = (
                        Path("profiles")
                        / COMBINED_VARIABLE_PLOT_FOLDER
                        / safe_label(COMBINED_VARIABLE_SOURCE)
                        / "climatology"
                        / leadtime_label
                        / (
                            f"time_"
                            f"{safe_label(context.time_range)}"
                            f"_lat_"
                            f"{safe_label(context.lat_range)}"
                            f"_lon_"
                            f"{safe_label(context.lon_range)}"
                        )
                        / metric
                        / METRIC_AGG_MODE
                        / IMPROVEMENT_AGG_MODE
                    )

                    filename = (
                        f"all_variables_"
                        f"{COMBINED_VARIABLE_SOURCE}_"
                        f"{metric}_"
                        f"{safe_label(period_dim)}_"
                        f"{leadtime_label}.png"
                    )

                    out_file = (
                        COMMON_PLOT_DIR
                        / common_path
                        / filename
                    )

                    if (
                        out_file.exists()
                        and not REGENERATE_PLOTS
                    ):
                        continue

                    print(f"Saving combined-variable climatological profile {out_file}")

                    plot_metric_profile(
                        das=plot_das,
                        var=variables_current[0],
                        metric=metric,
                        models=plot_models_current,
                        labels=plot_labels_current,
                        out_file=out_file,
                        time_range=context.time_range,
                        das_member=[None] * len(plot_das),
                        profile_dim=period_dim,
                        profile_label=context.period_label,
                        select_dim=plot_select_dim,
                        select_value=plot_select_value,
                        select_unit=plot_select_unit,
                        plot_single_members=False,
                        plot_legend=COMBINED_VARIABLE_PLOT_LEGEND,
                        improvement_unit=combined_variable_improvement_unit,
                        model_colors=plot_colors,
                        model_linestyles=plot_linestyles,
                        ylim=get_profile_ylim(
                            PROFILE_YLIMS,
                            metric,
                            variant=combined_variable_variant,
                        ),
                        **combined_profile_kwargs,
                    )

                    n += 1

    return n

# ==========================================================
# Combined-experiment data collection
# ==========================================================

def combine_experiments(
    group: Sequence[ProfileData],
    style: ComparisonStyle,
) -> tuple[ProfileData, list[str]]:
    first = group[0]
    labels = [style.labels[data.s.exp_dir] for data in group]
    print("\nCombined experiment mapping:")
    for label, data in zip(labels, group, strict=True):
        print(f"{label:>15} <- {data.s.exp_dir.name}")

    # A common reference is meaningful only for a common physical forecast
    # and analysis source. Preserve the existing first-reference convention
    # for experiments using different training climatology periods, but warn.
    reference_paths = {(data.s.input_fc, data.s.input_an) for data in group}
    if len(reference_paths) > 1:
        raise ValueError("Combined experiments use different forecast/analysis sources.")
    if len({data.clim_time_range for data in group}) > 1:
        print(
            "WARNING: combined experiments use different climatology periods. "
            "The common reference uses the first experiment's climatology. "
            "Use a fixed CLIM_TIME_RANGE for climatology-dependent comparisons."
        )

    metrics_by_model = {
        model: first.metrics[model]
        for model in ("fc", "clim-fc") if model in first.metrics
    }
    fields_by_model = {
        model: first.fields[model]
        for model in metrics_by_model
    }
    members_by_model = {
        model: first.members[model]
        for model in metrics_by_model if model in first.members
    }
    for label, data in zip(labels, group, strict=True):
        metrics_by_model[label] = data.metrics["mlfc"]
        fields_by_model[label] = data.fields["mlfc"]
        if "mlfc" in data.members:
            members_by_model[label] = data.members["mlfc"]

    return ProfileData(
        s=first.s,
        context=first.context,
        an=first.an,
        metrics=metrics_by_model,
        fields=fields_by_model,
        members=members_by_model,
        clim_time_range=first.clim_time_range,
    ), labels

# ==========================================================
# Combined-experiment profiles
# ==========================================================

def plot_combined_experiment_profiles(
    groups: dict[tuple, list[ProfileData]],
    *,
    comparison_name: str,
    style: ComparisonStyle,
    plot_kwargs: dict,
    combined_profile_kwargs: dict,
) -> int:
    n = 0
    combined_profile_kwargs = {
        **combined_profile_kwargs,
        "legend_descriptions": style.descriptions,
    }
    for group in groups.values():
        if not group:
            continue
        data, group_comparison_labels = combine_experiments(group, style)
        n += plot_combined_absolute_profiles(
            data,
            group_comparison_labels,
            comparison_name=comparison_name,
            style=style,
            plot_kwargs=plot_kwargs,
            combined_profile_kwargs=combined_profile_kwargs,
        )
        n += plot_combined_comparisons(
            data,
            group_comparison_labels,
            comparison_name=comparison_name,
            style=style,
            plot_kwargs=plot_kwargs,
            combined_profile_kwargs=combined_profile_kwargs,
        )
    return n


def get_combined_profile_selection(data: ProfileData) -> tuple[
    list[str], list[str], list[object], list[object]
]:
    context = data.context
    reference_ds = next(iter(data.metrics.values()))
    available_periods = get_available_periods(reference_ds, context)
    leadtime_profile_periods = (
        available_periods if PLOT_COMBINED_EXPERIMENT_LEADTIME_PROFILES else []
    )
    experiment_axis_leadtimes = (
        get_climatological_profile_leadtimes(
            reference_ds,
            leadtime_dim=context.leadtime_dim,
            wanted_leadtimes=COMBINED_EXPERIMENT_AXIS_LEADTIMES,
        )
        if PLOT_COMBINED_EXPERIMENT_AXIS_PROFILES else []
    )
    climatological_leadtimes = (
        get_climatological_profile_leadtimes(
            reference_ds,
            leadtime_dim=context.leadtime_dim,
            wanted_leadtimes=COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIMES,
        )
        if PLOT_COMBINED_EXPERIMENT_CLIMATOLOGICAL_PROFILES else []
    )
    return (
        available_periods,
        leadtime_profile_periods,
        experiment_axis_leadtimes,
        climatological_leadtimes,
    )


def plot_combined_absolute_profiles(
    data: ProfileData,
    group_comparison_labels: Sequence[str],
    *,
    comparison_name: str,
    style: ComparisonStyle,
    plot_kwargs: dict,
    combined_profile_kwargs: dict,
) -> int:
    context = data.context
    common_s = data.s
    period_dim = context.period_dim
    leadtime_agg_coord = context.leadtime_dim
    das_by_model = data.metrics
    members_by_combined_model = data.members
    comparison_colors = style.colors
    comparison_linestyles = style.linestyles
    comparison_descriptions_by_index = style.descriptions
    (
        available_periods,
        leadtime_profile_periods,
        experiment_axis_leadtimes,
        combined_experiment_climatological_profile_leadtimes,
    ) = get_combined_profile_selection(data)
    n = 0

    available_models = tuple(
        model
        for model in das_by_model
        if (
            model in PLOT_MODELS
            or (
                "mlfc" in PLOT_MODELS
                and model in group_comparison_labels
            )
        )
    )

    if not available_models:
        return 0

    available_metrics = [
        metric
        for metric in METRICS
        if (
            metric != "rank_histogram"
            and all(
                metric
                in das_by_model[
                    model
                ]
                for model
                in available_models
            )
        )
    ]

    print(
        "Plotting combined experiment "
        f"profiles {available_metrics} "
        f"for periods {available_periods}: "
        f"{group_comparison_labels}"
    )

    for metric in available_metrics:

        das = [
            das_by_model[
                model
            ][metric]
            for model
            in available_models
        ]

        das_member = []

        for model in available_models:

            member_ds = (
                members_by_combined_model.get(
                    model
                )
            )

            if (
                member_ds is not None
                and metric in member_ds
            ):
                das_member.append(
                    member_ds[metric]
                )

            else:
                das_member.append(None)

        # ----------------------------------------------
        # Experiment-axis profile
        # ----------------------------------------------

        if PLOT_COMBINED_EXPERIMENT_AXIS_PROFILES:
            leadtime_groups = (
                [experiment_axis_leadtimes]
                if COMBINE_COMBINED_EXPERIMENT_AXIS_LEADTIMES
                else [[lead] for lead in experiment_axis_leadtimes]
            )

            for period_value in available_periods:
                for lead_values in leadtime_groups:
                    if not lead_values:
                        continue
                    combined = len(lead_values) > 1
                    leadtime_label = (
                        "all_leadtimes" if combined
                        else f"leadtime_{safe_label(lead_values[0])}"
                    )

                    experiment_entries = [
                        (model, das_by_model[model][metric])
                        for model in group_comparison_labels
                        if model in das_by_model
                    ]
                    plot_das, plot_models, plot_labels, plot_colors = (
                        build_experiment_axis_leadtime_curves(
                            experiment_entries,
                            lead_values=lead_values,
                            period_dim=period_dim,
                            period_value=period_value,
                            leadtime_dim=leadtime_agg_coord,
                            leadtime_unit=context.leadtime_unit.value,
                            sort_numeric=COMBINED_EXPERIMENT_AXIS_SORT_NUMERIC,
                            color_mode=COMBINED_EXPERIMENT_AXIS_LEADTIME_COLORS,
                            shade_range=COMBINED_EXPERIMENT_AXIS_LEADTIME_SHADE_RANGE,
                        )
                    )

                    # Add constant-valued baseline curves over the
                    # experiment axis, separately for each lead time.
                    plot_das = list(plot_das)
                    plot_models = list(plot_models)
                    plot_labels = list(plot_labels)
                    plot_colors = dict(plot_colors)
                    plot_linestyles = {model: "-" for model in plot_models}

                    for reference_model in COMBINED_EXPERIMENT_AXIS_REFERENCE_LINES:
                        if reference_model not in ("fc", "clim-fc"):
                            raise ValueError(
                                f"Unsupported experiment-axis reference: {reference_model!r}"
                            )
                        reference_ds = das_by_model.get(reference_model)
                        if reference_ds is None or metric not in reference_ds:
                            continue

                        for index, lead_value in enumerate(lead_values):
                            reference_value = (
                                reference_ds[metric]
                                .sel({period_dim: period_value, leadtime_agg_coord: lead_value})
                                .squeeze(drop=True)
                            )
                            if reference_value.size != 1:
                                raise ValueError(
                                    f"Expected scalar {reference_model} reference at "
                                    f"lead time {lead_value}, got {reference_value.shape}"
                                )
                            reference_value = float(reference_value.compute().item())
                            reference_key = f"{reference_model}_leadtime_{index}"
                            plot_das.append(
                                xr.full_like(plot_das[index], reference_value).assign_coords(
                                    neural_band_lower=("experiment", np.full(plot_das[index].sizes["experiment"], np.nan)),
                                    neural_band_upper=("experiment", np.full(plot_das[index].sizes["experiment"], np.nan)),
                                )
                            )
                            plot_models.append(reference_key)
                            plot_labels.append(
                                f"{MODEL_LABELS.get(reference_model, reference_model)} "
                                f"· {plot_labels[index]}"
                            )
                            plot_colors[reference_key] = plot_colors[f"leadtime_{index}"]
                            plot_linestyles[reference_key] = (
                                "--" if reference_model == "fc" else ":"
                            )

                    has_references = len(plot_models) > len(lead_values)

                    common_path = (
                        Path("profiles")
                        / COMBINED_PLOT_FOLDER
                        / comparison_name
                        / "experiment_axis"
                        / "absolute"
                        / safe_label(period_dim)
                        / safe_label(period_value)
                        / leadtime_label
                        / (
                            f"time_{safe_label(context.time_range)}"
                            f"_lat_{safe_label(context.lat_range)}"
                            f"_lon_{safe_label(context.lon_range)}"
                        )
                        / metric
                        / METRIC_AGG_MODE
                        / IMPROVEMENT_AGG_MODE
                    )
                    filename = (
                        f"{common_s.var_fc}_{metric}_experiment_axis_"
                        f"{leadtime_label}.png"
                    )
                    out_file = COMMON_PLOT_DIR / common_path / filename
                    if out_file.exists() and not REGENERATE_PLOTS:
                        continue
                    print(f"Saving combined experiment-axis profile {out_file}")

                    plot_metric_profile(
                        das=plot_das if combined or has_references else plot_das[0],
                        var=common_s.var_fc,
                        metric=metric,
                        models=plot_models if combined or has_references else "mlfc",
                        labels=plot_labels if combined or has_references else "MLFC",
                        out_file=out_file,
                        time_range=context.time_range,
                        title_suffix=(
                            f" · Lead time {lead_values[0]}{context.leadtime_unit.value}"
                            if not combined else ""
                        ),
                        neural_spread=NEURAL_SPREAD if PLOT_NEURAL_SPREAD else None,
                        neural_spread_alpha=NEURAL_SPREAD_ALPHA,
                        profile_dim="experiment",
                        legend_descriptions=comparison_descriptions_by_index,
                        profile_label=(
                            COMBINED_EXPERIMENT_AXIS_LABEL
                            if COMBINED_EXPERIMENT_AXIS_LABEL is not None
                            else comparison_name.replace("_", " ").capitalize()
                        ),
                        select_dim=None,
                        select_value="all",
                        profile_markers=(
                            {
                                model: not model.startswith(
                                    ("fc_leadtime_", "clim-fc_leadtime_")
                                )
                                for model in plot_models
                            }
                            if combined or has_references else True
                        ),
                        profile_point_colors=None if combined else comparison_colors,
                        model_colors=plot_colors if combined or has_references else None,
                        model_linestyles=plot_linestyles if has_references else None,
                        profile_connect=COMBINED_EXPERIMENT_AXIS_CONNECT,
                        profile_tick_rotation=COMBINED_EXPERIMENT_AXIS_TICK_ROTATION,
                        plot_legend=(
                            PLOT_LEGEND
                            and (combined or has_references or COMPARISON_LABEL_USE_INDEX)
                        ),
                        ylim=get_profile_ylim(
                            PROFILE_YLIMS, metric, variant="absolute",
                        ),
                        **plot_kwargs,
                    )
                    n += 1

        for period_value in leadtime_profile_periods:

            common_path = (
                Path("profiles")
                / COMBINED_PLOT_FOLDER
                / comparison_name
                / "absolute"
                / safe_label(period_dim)
                / safe_label(
                    period_value
                )
                / (
                    f"time_"
                    f"{safe_label(context.time_range)}"
                    f"_lat_"
                    f"{safe_label(context.lat_range)}"
                    f"_lon_"
                    f"{safe_label(context.lon_range)}"
                )
                / metric
                / METRIC_AGG_MODE
                / IMPROVEMENT_AGG_MODE
            )

            filename = (
                f"{common_s.var_fc}_"
                f"{metric}_"
                f"{LEADTIME_AGG_MODE}lt.png"
            )

            out_file = (
                COMMON_PLOT_DIR
                / common_path
                / filename
            )

            if (
                out_file.exists()
                and not REGENERATE_PLOTS
            ):
                continue

            print(f"Saving combined profile {out_file}")

            plot_metric_profile(
                das=das,
                var=common_s.var_fc,
                metric=metric,
                models=available_models,
                labels=tuple(
                    MODEL_LABELS.get(model, model)
                    for model in available_models
                ),
                out_file=out_file,
                time_range=context.time_range,
                das_member=das_member,
                profile_dim=leadtime_agg_coord,
                profile_label=context.leadtime_label,
                select_value=period_value,
                select_dim=period_dim,
                select_unit=context.clim_period.value,
                plot_single_members=PLOT_PHYSICAL_MEMBERS,
                plot_legend=PLOT_LEGEND,
                model_colors=comparison_colors,
                model_linestyles=comparison_linestyles,
                ylim=get_profile_ylim(
                    PROFILE_YLIMS,
                    metric,
                    variant="absolute",
                ),
                **combined_profile_kwargs,
            )

            n += 1

        # ----------------------------------------------
        # Climatological-period profile
        # ----------------------------------------------

        if PLOT_COMBINED_EXPERIMENT_CLIMATOLOGICAL_PROFILES:
            climatological_das = [
                prepare_climatological_profile_da(
                    da,
                    period_dim=period_dim,
                    clim_period=context.clim_period,
                )
                for da in das
            ]

            climatological_das_member = [
                prepare_climatological_profile_da(
                    da,
                    period_dim=period_dim,
                    clim_period=context.clim_period,
                )
                for da in das_member
            ]

            leadtime_groups = (
                [combined_experiment_climatological_profile_leadtimes]
                if COMBINE_COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIMES
                else [
                    [lead_value]
                    for lead_value in combined_experiment_climatological_profile_leadtimes
                ]
            )

            for lead_values in leadtime_groups:
                if not lead_values:
                    continue

                combined = len(lead_values) > 1

                leadtime_label = (
                    "all_leadtimes"
                    if combined
                    else f"leadtime_{safe_label(lead_values[0])}"
                )

                common_path = (
                    Path("profiles")
                    / COMBINED_PLOT_FOLDER
                    / comparison_name
                    / "climatology"
                    / "absolute"
                    / leadtime_label
                    / (
                        f"time_"
                        f"{safe_label(context.time_range)}"
                        f"_lat_"
                        f"{safe_label(context.lat_range)}"
                        f"_lon_"
                        f"{safe_label(context.lon_range)}"
                    )
                    / metric
                    / METRIC_AGG_MODE
                    / IMPROVEMENT_AGG_MODE
                )

                filename = (
                    f"{common_s.var_fc}_"
                    f"{metric}_"
                    f"{safe_label(period_dim)}_"
                    f"{leadtime_label}.png"
                )

                out_file = (
                    COMMON_PLOT_DIR
                    / common_path
                    / filename
                )

                if (
                    out_file.exists()
                    and not REGENERATE_PLOTS
                ):
                    continue

                print(f"Saving combined climatological profile {out_file}")

                plot_das = climatological_das
                plot_models_current = available_models
                plot_labels_current = tuple(
                    MODEL_LABELS.get(model, model)
                    for model in available_models
                )
                plot_das_member = climatological_das_member
                plot_colors = comparison_colors
                plot_linestyles = comparison_linestyles
                plot_select_dim = leadtime_agg_coord
                plot_select_value = lead_values[0]
                plot_select_unit = context.leadtime_unit.value

                if combined:
                    (
                        plot_das,
                        plot_models_current,
                        plot_labels_current,
                        plot_das_member,
                        plot_colors,
                        plot_linestyles,
                    ) = expand_climatological_leadtimes(
                        climatological_das,
                        available_models,
                        lead_values,
                        leadtime_dim=leadtime_agg_coord,
                        leadtime_unit=context.leadtime_unit.value,
                        color_mode=COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIME_COLORS,
                        shade_range=COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIME_SHADE_RANGE,
                        labels=plot_labels_current,
                        das_member=climatological_das_member,
                        model_colors=comparison_colors,
                        model_linestyles=comparison_linestyles,
                    )

                    plot_select_dim = None
                    plot_select_value = "all"
                    plot_select_unit = None

                plot_metric_profile(
                    das=plot_das,
                    var=common_s.var_fc,
                    metric=metric,
                    models=plot_models_current,
                    labels=plot_labels_current,
                    out_file=out_file,
                    time_range=context.time_range,
                    das_member=plot_das_member,
                    profile_dim=period_dim,
                    profile_label=context.period_label,
                    select_dim=plot_select_dim,
                    select_value=plot_select_value,
                    select_unit=plot_select_unit,
                    plot_single_members=PLOT_PHYSICAL_MEMBERS,
                    plot_legend=PLOT_LEGEND,
                    model_colors=plot_colors,
                    model_linestyles=plot_linestyles,
                    ylim=get_profile_ylim(
                        PROFILE_YLIMS,
                        metric,
                        variant="absolute",
                    ),
                    **combined_profile_kwargs,
                )

                n += 1

    return n


def plot_combined_comparisons(
    data: ProfileData,
    group_comparison_labels: Sequence[str],
    *,
    comparison_name: str,
    style: ComparisonStyle,
    plot_kwargs: dict,
    combined_profile_kwargs: dict,
) -> int:
    context = data.context
    common_s = data.s
    period_dim = context.period_dim
    leadtime_agg_coord = context.leadtime_dim
    das_by_model = data.metrics
    comparison_source_by_model = data.fields
    comparison_colors = style.colors
    comparison_linestyles = style.linestyles
    comparison_descriptions_by_index = style.descriptions
    (
        available_periods,
        leadtime_profile_periods,
        experiment_axis_leadtimes,
        combined_experiment_climatological_profile_leadtimes,
    ) = get_combined_profile_selection(data)
    n = 0

    for (
        baseline_model,
        target_model,
    ) in MODEL_COMPARISONS:

        # ----------------------------------------------
        # Multiple ML experiments against common baseline
        # ----------------------------------------------

        if target_model == "mlfc":

            if (
                baseline_model
                not in das_by_model
            ):
                continue

            baseline_ds = (
                comparison_source_by_model[
                    baseline_model
                ]
            )

            for metric in METRICS:

                if (
                    metric
                    == "rank_histogram"
                ):
                    continue

                if metric not in baseline_ds:
                    continue

                comparison_by_variant: dict[
                    str,
                    list[
                        tuple[
                            str,
                            xr.DataArray,
                        ]
                    ],
                ] = {}


                for (
                    experiment_label
                ) in group_comparison_labels:

                    if (
                        experiment_label
                        not in das_by_model
                    ):
                        continue

                    target_ds = (
                        comparison_source_by_model[
                            experiment_label
                        ]
                    )

                    if (
                        metric
                        not in target_ds
                    ):
                        continue

                    improvements = (
                        get_aggregated_metric_improvements(
                            baseline_ds,
                            target_ds,
                            metric=metric,
                            baseline_model=baseline_model,
                            target_model=experiment_label,
                            an=data.an,
                            metric_agg_mode=METRIC_AGG_MODE,
                            improvement_agg_mode=IMPROVEMENT_AGG_MODE,
                            improvement_statistics=IMPROVEMENT_STATISTICS,
                        )
                    )

                    for (
                        generated_name,
                        comparison_da,
                    ) in improvements.items():

                        variant = (
                            get_improvement_variant(
                                generated_name
                            )
                        )

                        comparison_by_variant.setdefault(
                            variant,
                            [],
                        ).append(
                            (
                                experiment_label,
                                comparison_da,
                            )
                        )

                for (
                    variant,
                    entries,
                ) in (
                    comparison_by_variant.items()
                ):

                    if not entries:
                        continue

                    comparison_models = tuple(
                        label
                        for label, _
                        in entries
                    )

                    comparison_das = [
                        da
                        for _, da
                        in entries
                    ]

                    comparison_variant = (
                        f"{target_model}_vs_"
                        f"{baseline_model}_"
                        f"{variant}"
                    )

                    improvement_unit = IMPROVEMENT_UNITS[variant]

                    # ----------------------------------
                    # Experiment-axis comparison profile
                    # ----------------------------------

                    if PLOT_COMBINED_EXPERIMENT_AXIS_PROFILES:
                        leadtime_groups = (
                            [experiment_axis_leadtimes]
                            if COMBINE_COMBINED_EXPERIMENT_AXIS_LEADTIMES
                            else [[lead] for lead in experiment_axis_leadtimes]
                        )
                        for period_value in available_periods:
                            for lead_values in leadtime_groups:
                                if not lead_values:
                                    continue
                                combined = len(lead_values) > 1
                                leadtime_label = (
                                    "all_leadtimes" if combined
                                    else f"leadtime_{safe_label(lead_values[0])}"
                                )
                                plot_das, plot_models, plot_labels, plot_colors = (
                                    build_experiment_axis_leadtime_curves(
                                        entries,
                                        lead_values=lead_values,
                                        period_dim=period_dim,
                                        period_value=period_value,
                                        leadtime_dim=leadtime_agg_coord,
                                        leadtime_unit=context.leadtime_unit.value,
                                        sort_numeric=COMBINED_EXPERIMENT_AXIS_SORT_NUMERIC,
                                        color_mode=COMBINED_EXPERIMENT_AXIS_LEADTIME_COLORS,
                                    )
                                )

                                common_path = (
                                    Path("profiles")
                                    / COMBINED_PLOT_FOLDER
                                    / comparison_name
                                    / "experiment_axis"
                                    / "comparisons"
                                    / safe_label(comparison_variant)
                                    / safe_label(period_dim)
                                    / safe_label(period_value)
                                    / leadtime_label
                                    / (
                                        f"time_{safe_label(context.time_range)}"
                                        f"_lat_{safe_label(context.lat_range)}"
                                        f"_lon_{safe_label(context.lon_range)}"
                                    )
                                    / metric
                                    / METRIC_AGG_MODE
                                    / IMPROVEMENT_AGG_MODE
                                )

                                filename = (
                                    f"{common_s.var_fc}_{metric}_"
                                    f"{safe_label(comparison_variant)}_"
                                    f"experiment_axis_{leadtime_label}.png"
                                )

                                out_file = COMMON_PLOT_DIR / common_path / filename
                                if out_file.exists() and not REGENERATE_PLOTS:
                                    continue

                                print(f"Saving combined comparison experiment-axis profile {out_file}")

                                plot_metric_profile(
                                    das=plot_das if combined else plot_das[0],
                                    var=common_s.var_fc,
                                    metric=metric,
                                    models=plot_models if combined else "mlfc",
                                    labels=plot_labels if combined else "MLFC",
                                    out_file=out_file,
                                    time_range=context.time_range,
                                    title_suffix=(
                                        f" · Lead time {lead_values[0]}{context.leadtime_unit.value}"
                                        if not combined else ""
                                    ),
                                    neural_spread=NEURAL_SPREAD if PLOT_NEURAL_SPREAD else None,
                                    neural_spread_alpha=NEURAL_SPREAD_ALPHA,
                                    profile_dim="experiment",
                                    legend_descriptions=comparison_descriptions_by_index,
                                    profile_label=(
                                        COMBINED_EXPERIMENT_AXIS_LABEL
                                        if COMBINED_EXPERIMENT_AXIS_LABEL is not None
                                        else comparison_name.replace("_", " ").capitalize()
                                    ),
                                    select_dim=None,
                                    select_value="all",
                                    profile_markers=True,
                                    profile_point_colors=None if combined else comparison_colors,
                                    model_colors=plot_colors if combined else None,
                                    profile_connect=COMBINED_EXPERIMENT_AXIS_CONNECT,
                                    profile_tick_rotation=COMBINED_EXPERIMENT_AXIS_TICK_ROTATION,
                                    profile_zero_line=False,
                                    improvement_unit=improvement_unit,
                                    plot_legend=(
                                        PLOT_LEGEND
                                        and (combined or COMPARISON_LABEL_USE_INDEX)
                                    ),
                                    ylim=get_profile_ylim(
                                        PROFILE_YLIMS, metric, variant=variant,
                                    ),
                                    **plot_kwargs,
                                )
                                n += 1

                    for (
                        period_value
                    ) in leadtime_profile_periods:

                        common_path = (
                            Path("profiles")
                            / COMBINED_PLOT_FOLDER
                            / comparison_name
                            / "comparisons"
                            / safe_label(
                                comparison_variant
                            )
                            / safe_label(period_dim)
                            / safe_label(
                                period_value
                            )
                            / (
                                f"time_"
                                f"{safe_label(context.time_range)}"
                                f"_lat_"
                                f"{safe_label(context.lat_range)}"
                                f"_lon_"
                                f"{safe_label(context.lon_range)}"
                            )
                            / metric
                            / METRIC_AGG_MODE
                            / IMPROVEMENT_AGG_MODE
                        )

                        filename = (
                            f"{common_s.var_fc}_"
                            f"{metric}_"
                            f"{safe_label(comparison_variant)}_"
                            f"{LEADTIME_AGG_MODE}lt.png"
                        )

                        out_file = (
                            COMMON_PLOT_DIR
                            / common_path
                            / filename
                        )

                        if (
                            out_file.exists()
                            and not REGENERATE_PLOTS
                        ):
                            continue

                        print(f"Saving combined comparison profile {out_file}")

                        plot_metric_profile(
                            das=comparison_das,
                            var=common_s.var_fc,
                            metric=metric,
                            models=comparison_models,
                            labels=comparison_models,
                            out_file=out_file,
                            time_range=context.time_range,
                            das_member=[
                                None
                                for _
                                in comparison_das
                            ],
                            profile_dim=leadtime_agg_coord,
                            profile_label=context.leadtime_label,
                            select_value=period_value,
                            select_dim=period_dim,
                            select_unit=context.clim_period.value,
                            plot_single_members=False,
                            plot_legend=PLOT_LEGEND,
                            improvement_unit=improvement_unit,
                            model_colors=comparison_colors,
                            model_linestyles=comparison_linestyles,
                            ylim=get_profile_ylim(
                                PROFILE_YLIMS,
                                metric,
                                variant=variant,
                            ),
                            **combined_profile_kwargs,
                        )

                        n += 1

                    # ----------------------------------
                    # Climatological-period profiles
                    # ----------------------------------

                    if PLOT_COMBINED_EXPERIMENT_CLIMATOLOGICAL_PROFILES:
                        climatological_comparison_das = [
                            prepare_climatological_profile_da(
                                da,
                                period_dim=period_dim,
                                clim_period=context.clim_period,
                            )
                            for da in comparison_das
                        ]

                        leadtime_groups = (
                            [combined_experiment_climatological_profile_leadtimes]
                            if COMBINE_COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIMES
                            else [
                                [lead_value]
                                for lead_value in combined_experiment_climatological_profile_leadtimes
                            ]
                        )

                        for lead_values in leadtime_groups:
                            if not lead_values:
                                continue

                            combined = len(lead_values) > 1

                            leadtime_label = (
                                "all_leadtimes"
                                if combined
                                else f"leadtime_{safe_label(lead_values[0])}"
                            )

                            common_path = (
                                Path("profiles")
                                / COMBINED_PLOT_FOLDER
                                / comparison_name
                                / "climatology"
                                / "comparisons"
                                / safe_label(
                                    comparison_variant
                                )
                                / leadtime_label
                                / (
                                    f"time_"
                                    f"{safe_label(context.time_range)}"
                                    f"_lat_"
                                    f"{safe_label(context.lat_range)}"
                                    f"_lon_"
                                    f"{safe_label(context.lon_range)}"
                                )
                                / metric
                                / METRIC_AGG_MODE
                                / IMPROVEMENT_AGG_MODE
                            )

                            filename = (
                                f"{common_s.var_fc}_"
                                f"{metric}_"
                                f"{safe_label(comparison_variant)}_"
                                f"{safe_label(period_dim)}_"
                                f"{leadtime_label}.png"
                            )

                            out_file = (
                                COMMON_PLOT_DIR
                                / common_path
                                / filename
                            )

                            if (
                                out_file.exists()
                                and not REGENERATE_PLOTS
                            ):
                                continue

                            print(f"Saving combined climatological comparison profile {out_file}")

                            plot_das = climatological_comparison_das
                            plot_models_current = comparison_models
                            plot_labels_current = comparison_models
                            plot_colors = comparison_colors
                            plot_linestyles = comparison_linestyles
                            plot_select_dim = leadtime_agg_coord
                            plot_select_value = lead_values[0]
                            plot_select_unit = context.leadtime_unit.value

                            if combined:
                                (
                                    plot_das,
                                    plot_models_current,
                                    plot_labels_current,
                                    _,
                                    plot_colors,
                                    plot_linestyles,
                                ) = expand_climatological_leadtimes(
                                    climatological_comparison_das,
                                    comparison_models,
                                    lead_values,
                                    leadtime_dim=leadtime_agg_coord,
                                    leadtime_unit=context.leadtime_unit.value,
                                    color_mode=(
                                        COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIME_COLORS
                                    ),
                                    labels=plot_labels_current,
                                    model_colors=comparison_colors,
                                    model_linestyles=comparison_linestyles,
                                )

                                plot_select_dim = None
                                plot_select_value = "all"
                                plot_select_unit = None

                            plot_metric_profile(
                                das=plot_das,
                                var=common_s.var_fc,
                                metric=metric,
                                models=plot_models_current,
                                labels=plot_labels_current,
                                out_file=out_file,
                                time_range=context.time_range,
                                das_member=[None] * len(plot_das),
                                profile_dim=period_dim,
                                profile_label=context.period_label,
                                select_dim=plot_select_dim,
                                select_value=plot_select_value,
                                select_unit=plot_select_unit,
                                plot_single_members=False,
                                plot_legend=PLOT_LEGEND,
                                improvement_unit=improvement_unit,
                                model_colors=plot_colors,
                                model_linestyles=plot_linestyles,
                                ylim=get_profile_ylim(
                                    PROFILE_YLIMS,
                                    metric,
                                    variant=variant,
                                ),
                                **combined_profile_kwargs,
                            )

                            n += 1

        # ----------------------------------------------
        # Comparison between common non-ML models, e.g. FC -> clim-FC.
        # ----------------------------------------------

        else:

            if (
                baseline_model
                not in das_by_model
            ):
                continue

            if (
                target_model
                not in das_by_model
            ):
                continue

            baseline_ds = (
                comparison_source_by_model[
                    baseline_model
                ]
            )

            target_ds = (
                comparison_source_by_model[
                    target_model
                ]
            )

            comparison_metrics = [
                metric
                for metric in METRICS
                if (
                    metric
                    != "rank_histogram"
                    and metric
                    in baseline_ds
                    and metric
                    in target_ds
                )
            ]

            for metric in comparison_metrics:

                improvements = (
                    get_aggregated_metric_improvements(
                        baseline_ds,
                        target_ds,
                        metric=metric,
                        baseline_model=baseline_model,
                        target_model=target_model,
                        an=data.an,
                        metric_agg_mode=METRIC_AGG_MODE,
                        improvement_agg_mode=IMPROVEMENT_AGG_MODE,
                        improvement_statistics=IMPROVEMENT_STATISTICS,
                    )
                )

                for (
                    comparison_model,
                    comparison_da,
                ) in improvements.items():

                    (
                        variant,
                        improvement_unit,
                        comparison_label,
                    ) = get_comparison_plot_meta(
                        baseline_model,
                        target_model,
                        comparison_model,
                        COMPARISON_LABELS_MAP,
                    )

                    for (
                        period_value
                    ) in leadtime_profile_periods:

                        common_path = (
                            Path("profiles")
                            / COMBINED_PLOT_FOLDER
                            / comparison_name
                            / "comparisons"
                            / safe_label(
                                comparison_model
                            )
                            / safe_label(period_dim)
                            / safe_label(
                                period_value
                            )
                            / (
                                f"time_"
                                f"{safe_label(context.time_range)}"
                                f"_lat_"
                                f"{safe_label(context.lat_range)}"
                                f"_lon_"
                                f"{safe_label(context.lon_range)}"
                            )
                            / metric
                            / METRIC_AGG_MODE
                            / IMPROVEMENT_AGG_MODE
                        )

                        filename = (
                            f"{common_s.var_fc}_"
                            f"{metric}_"
                            f"{safe_label(comparison_model)}_"
                            f"{LEADTIME_AGG_MODE}lt.png"
                        )

                        out_file = (
                            COMMON_PLOT_DIR
                            / common_path
                            / filename
                        )

                        if (
                            out_file.exists()
                            and not REGENERATE_PLOTS
                        ):
                            continue

                        print(f"Saving combined comparison profile {out_file}")

                        plot_metric_profile(
                            das=[
                                comparison_da
                            ],
                            var=common_s.var_fc,
                            metric=metric,
                            models=(
                                comparison_model,
                            ),
                            labels=(comparison_label,),
                            out_file=out_file,
                            time_range=context.time_range,
                            das_member=[None],
                            profile_dim=leadtime_agg_coord,
                            profile_label=context.leadtime_label,
                            select_value=period_value,
                            select_dim=period_dim,
                            select_unit=context.clim_period.value,
                            plot_single_members=False,
                            plot_legend=PLOT_LEGEND,
                            improvement_unit=improvement_unit,
                            ylim=get_profile_ylim(
                                PROFILE_YLIMS,
                                metric,
                                variant=variant,
                            ),
                            **combined_profile_kwargs,
                        )

                        n += 1

                    # ----------------------------------
                    # Climatological-period profile
                    # ----------------------------------

                    if PLOT_COMBINED_EXPERIMENT_CLIMATOLOGICAL_PROFILES:
                        climatological_comparison_da = (
                            prepare_climatological_profile_da(
                                comparison_da,
                                period_dim=period_dim,
                                clim_period=context.clim_period,
                            )
                        )

                        leadtime_groups = (
                            [combined_experiment_climatological_profile_leadtimes]
                            if COMBINE_COMBINED_EXPERIMENT_CLIMATOLOGICAL_LEADTIMES
                            else [
                                [lead_value]
                                for lead_value in combined_experiment_climatological_profile_leadtimes
                            ]
                        )

                        for lead_values in leadtime_groups:
                            if not lead_values:
                                continue

                            combined = len(lead_values) > 1

                            leadtime_label = (
                                "all_leadtimes"
                                if combined
                                else f"leadtime_{safe_label(lead_values[0])}"
                            )

                            common_path = (
                                Path("profiles")
                                / COMBINED_PLOT_FOLDER
                                / comparison_name
                                / "climatology"
                                / "comparisons"
                                / safe_label(
                                    comparison_model
                                )
                                / leadtime_label
                                / (
                                    f"time_"
                                    f"{safe_label(context.time_range)}"
                                    f"_lat_"
                                    f"{safe_label(context.lat_range)}"
                                    f"_lon_"
                                    f"{safe_label(context.lon_range)}"
                                )
                                / metric
                                / METRIC_AGG_MODE
                                / IMPROVEMENT_AGG_MODE
                            )

                            filename = (
                                f"{common_s.var_fc}_"
                                f"{metric}_"
                                f"{safe_label(comparison_model)}_"
                                f"{safe_label(period_dim)}_"
                                f"{leadtime_label}.png"
                            )

                            out_file = (
                                COMMON_PLOT_DIR
                                / common_path
                                / filename
                            )

                            if (
                                out_file.exists()
                                and not REGENERATE_PLOTS
                            ):
                                continue

                            print(f"Saving combined climatological comparison profile {out_file}")

                            plot_das = [
                                climatological_comparison_da
                            ]
                            plot_models_current = (
                                comparison_model,
                            )
                            plot_labels_current = (comparison_label,)
                            plot_colors = None
                            plot_select_dim = leadtime_agg_coord
                            plot_select_value = lead_values[0]
                            plot_select_unit = context.leadtime_unit.value

                            if combined:
                                (
                                    plot_das,
                                    plot_models_current,
                                    plot_labels_current,
                                    _,
                                    plot_colors,
                                    _,
                                ) = expand_climatological_leadtimes(
                                    plot_das,
                                    plot_models_current,
                                    lead_values,
                                    leadtime_dim=leadtime_agg_coord,
                                    leadtime_unit=context.leadtime_unit.value,
                                    labels=plot_labels_current,
                                )

                                plot_select_dim = None
                                plot_select_value = "all"
                                plot_select_unit = None

                            plot_metric_profile(
                                das=plot_das,
                                var=common_s.var_fc,
                                metric=metric,
                                models=plot_models_current,
                                labels=plot_labels_current,
                                out_file=out_file,
                                time_range=context.time_range,
                                das_member=[None] * len(plot_das),
                                profile_dim=period_dim,
                                profile_label=context.period_label,
                                select_dim=plot_select_dim,
                                select_value=plot_select_value,
                                select_unit=plot_select_unit,
                                plot_single_members=False,
                                plot_legend=PLOT_LEGEND,
                                improvement_unit=improvement_unit,
                                model_colors=plot_colors,
                                ylim=get_profile_ylim(
                                    PROFILE_YLIMS,
                                    metric,
                                    variant=variant,
                                ),
                                **combined_profile_kwargs,
                            )

                            n += 1

    return n

# ==========================================================
# Main
# ==========================================================

def main() -> None:
    plot_individual = (
        PLOT_INDIVIDUAL_LEADTIME_PROFILES
        or PLOT_INDIVIDUAL_CLIMATOLOGICAL_PROFILES
    )
    plot_combined_variables = (
        PLOT_COMBINED_VARIABLE_LEADTIME_PROFILES
        or PLOT_COMBINED_VARIABLE_CLIMATOLOGICAL_PROFILES
    )
    plot_combined_experiments = (
        PLOT_COMBINED_EXPERIMENT_LEADTIME_PROFILES
        or PLOT_COMBINED_EXPERIMENT_CLIMATOLOGICAL_PROFILES
        or PLOT_COMBINED_EXPERIMENT_AXIS_PROFILES
    )
    if not (plot_individual or plot_combined_variables or plot_combined_experiments):
        raise ValueError("No profile plot types enabled.")

    root, settings = get_selection()
    settings, common_times = get_common_evaluation_times(settings)
    if not settings or common_times is None:
        print("No completed experiments available.")
        return
    print(f"Found {len(settings)} matching completed experiment(s) in {root}")

    plot_kwargs, profile_kwargs, combined_profile_kwargs = get_profile_kwargs()
    comparison_name = COMPARISON_NAME if COMPARISON_NAME is not None else root.name
    style = get_comparison_style(settings) if plot_combined_experiments else None

    models = get_required_models(("fc", "mlfc", *PLOT_MODELS), MODEL_COMPARISONS)
    if (
        (plot_combined_variables and COMBINED_VARIABLE_SOURCE == "clim-fc")
        or (
            PLOT_COMBINED_EXPERIMENT_AXIS_PROFILES
            and "clim-fc" in COMBINED_EXPERIMENT_AXIS_REFERENCE_LINES
        )
    ):
        models = get_required_models((*models, "clim-fc"))

    metrics_to_compute = get_required_improvement_metrics(list(METRICS))
    variable_groups: dict[tuple, VariableGroup] = {}
    experiment_groups: dict[tuple, list[ProfileData]] = defaultdict(list)
    n = 0

    for s in settings:
        data = prepare_profiles(
            s,
            common_times=common_times,
            metrics=metrics_to_compute,
            models=models,
        )
        if not data.metrics:
            print(f"No metrics available for {s.output_name}")
            continue
        if plot_individual:
            n += plot_individual_profiles(data, profile_kwargs)
        if plot_combined_variables:
            accumulate_combined_variables(data, variable_groups)
        if plot_combined_experiments and "mlfc" in data.metrics:
            key = (s.var_fc, s.region_name, data.context.group_key())
            experiment_groups[key].append(data)

    if plot_combined_variables:
        n += plot_combined_variable_profiles(variable_groups, combined_profile_kwargs)
    if plot_combined_experiments and style is not None:
        n += plot_combined_experiment_profiles(
            experiment_groups,
            comparison_name=comparison_name,
            style=style,
            plot_kwargs=plot_kwargs,
            combined_profile_kwargs=combined_profile_kwargs,
        )

    print(f"Done. Saved {n} plots.")

# ==========================================================
# Profile representation helpers
# ==========================================================

def get_period_profile_label(
    period_reference: str,
    clim_period: ClimPeriod,
) -> str:
    """Return a human-readable x-axis label for climatological profiles."""
    reference_label = {
        "init": "Initialization",
        "valid": "Valid",
    }.get(period_reference)

    if reference_label is None:
        raise ValueError(
            f"Unsupported period_reference={period_reference!r}. "
            "Choose 'init' or 'valid'."
        )

    period_value = clim_period.value
    period_label = {
        "month": "month",
        "day": "day of month",
        "dayofyear": "day of year",
        "year": "year",
        "month_hour": "month/hour",
        "day_hour": "day/hour",
        "dayofyear_hour": "day of year/hour",
    }.get(
        period_value,
        period_value.replace("_", " "),
    )

    return f"{reference_label} {period_label}"


def get_improvement_variant(
    comparison_name: str,
) -> str:

    if comparison_name.endswith("_improved_percentage"):
        return "improved_percentage"

    if comparison_name.endswith("_percentage"):
        return "percentage"

    if comparison_name.endswith("_difference"):
        return "difference"

    if comparison_name.endswith("_normalized"):
        return "normalized"

    raise ValueError(
        f"Cannot determine improvement representation "
        f"from comparison name {comparison_name!r}."
    )


def get_comparison_plot_meta(
    baseline_model: str,
    target_model: str,
    comparison_model: str,
    comparison_labels_map: dict,
) -> tuple[str, str, str]:
    """Return comparison variant, plotting unit, and display label."""
    variant = get_improvement_variant(comparison_model)
    improvement_unit = IMPROVEMENT_UNITS[variant]
    comparison_label = comparison_labels_map.get(
        (baseline_model, target_model, variant),
        comparison_model,
    )
    return variant, improvement_unit, comparison_label


def get_profile_ylim(
    profile_ylims: dict,
    metric: str,
    *,
    variant: str = "absolute",
) -> tuple[float, float] | None:
    """Return optional y-axis limits for a metric-profile variant."""
    return profile_ylims.get(variant, {}).get(metric)


def prepare_climatological_profile_da(
    da: xr.DataArray | None,
    *,
    period_dim: str,
    clim_period: ClimPeriod,
) -> xr.DataArray | None:
    """Prepare a metric DataArray for a climatological-period profile.

    The aggregate ``"all"`` period is removed. Month and day-of-year
    coordinates are converted to integers so ``plot_metric_profile`` can format the
    climatological x axis correctly.
    """
    if da is None:
        return None

    if period_dim not in da.dims:
        raise ValueError(
            f"Climatological period dimension {period_dim!r} not found "
            f"in {da.dims}."
        )

    period_values = [
        value
        for value in da[period_dim].values
        if str(value) != "all"
    ]

    da = da.sel({period_dim: period_values})

    if clim_period in {
        ClimPeriod.MONTH,
        ClimPeriod.DAYOFYEAR,
    }:
        period_values = np.asarray(
            [int(value) for value in da[period_dim].values],
            dtype=int,
        )
        da = da.assign_coords({period_dim: period_values})

    return da


def get_climatological_profile_leadtimes(
    reference: xr.DataArray | xr.Dataset,
    *,
    leadtime_dim: str,
    wanted_leadtimes: list[object] | tuple[object, ...] | None,
) -> list[object]:
    """Return lead times to use as fixed values in climatological profiles."""
    available = list(reference[leadtime_dim].values)

    if wanted_leadtimes is None:
        return available

    wanted = {str(value) for value in wanted_leadtimes}

    return [
        value
        for value in available
        if str(value) in wanted
    ]

# ==========================================================
# Color and shading
# ==========================================================

ColorMode = Literal["shades", "colors"]
Color = str | tuple[float, float, float]

def get_leadtime_colors(
    n_leadtimes: int,
    *,
    color_mode: ColorMode = "shades",
    base_color: str = "tab:blue",
    shade_range: tuple[float, float] = (0.4, 1.0),
) -> list[Color]:
    """Return one color per lead time."""
    if color_mode not in {"shades", "colors"}:
        raise ValueError(f"Unsupported color_mode={color_mode!r}")

    if not (0.0 <= shade_range[0] <= shade_range[1] <= 1.0):
        raise ValueError(f"Invalid shade_range={shade_range!r}")

    default_colors = matplotlib.rcParams[
        "axes.prop_cycle"
    ].by_key()["color"]

    if color_mode == "colors":
        return [
            default_colors[i % len(default_colors)]
            for i in range(n_leadtimes)
        ]

    base_rgb = np.asarray(to_rgb(base_color))
    fractions = np.linspace(*shade_range, n_leadtimes)

    return [
        tuple(
            float(value)
            for value in 1.0 - (1.0 - base_rgb) * fraction
        )
        for fraction in fractions
    ]


def expand_climatological_leadtimes(
    das: Sequence[xr.DataArray],
    models: Sequence[str],
    lead_values: Sequence[str | int | float],
    *,
    leadtime_dim: str,
    leadtime_unit: str | None,
    color_mode: ColorMode = "shades",
    das_member: Sequence[xr.DataArray | None] | None = None,
    labels: Sequence[str] | None = None,
    model_colors: dict[str, str] | None = None,
    model_linestyles: dict[str, str] | None = None,
    shade_range: tuple[float, float] = (0.4, 1.0),
) -> tuple[
    list[xr.DataArray],
    tuple[str, ...],
    tuple[str, ...],
    list[xr.DataArray | None],
    dict[str, Color],
    dict[str, str],
]:
    """Expand model x lead time into explicitly styled profile curves."""
    models = list(models)
    labels = models if labels is None else list(labels)

    if len(labels) != len(models):
        raise ValueError(
            "Select the same number of labels and models. "
            f"Got {len(labels)} labels and {len(models)} models."
        )

    das_member = (
        [None] * len(das)
        if das_member is None
        else list(das_member)
    )

    if len(das) != len(models) or len(das_member) != len(models):
        raise ValueError(
            "das, models, and das_member must have the same length."
        )

    default_colors = matplotlib.rcParams[
        "axes.prop_cycle"
    ].by_key()["color"]

    unit = leadtime_unit[:1].upper() if leadtime_unit else ""

    expanded_das: list[xr.DataArray] = []
    expanded_models: list[str] = []
    expanded_labels: list[str] = []
    expanded_das_member: list[xr.DataArray | None] = []
    expanded_colors: dict[str, Color] = {}
    expanded_linestyles: dict[str, str] = {}

    for model_index, (
        model,
        display_model,
        da,
        da_member,
    ) in enumerate(
        zip(models, labels, das, das_member, strict=True)
    ):
        base_color = (
            model_colors[model]
            if model_colors is not None and model in model_colors
            else default_colors[model_index % len(default_colors)]
        )

        leadtime_colors = get_leadtime_colors(
            len(lead_values),
            color_mode=color_mode,
            base_color=base_color,
            shade_range=shade_range,
        )

        linestyle = (
            model_linestyles.get(model, "-")
            if model_linestyles is not None
            else "-"
        )

        for lead_index, lead_value in enumerate(lead_values):
            label = f"{model} · {lead_value}{unit}"
            display_label = f"{display_model} · {lead_value}{unit}"

            expanded_das.append(
                da.sel({leadtime_dim: lead_value})
            )

            expanded_models.append(label)
            expanded_labels.append(display_label)

            expanded_das_member.append(
                None
                if da_member is None
                else da_member.sel({leadtime_dim: lead_value})
            )

            expanded_colors[label] = leadtime_colors[lead_index]
            expanded_linestyles[label] = linestyle

    return (
        expanded_das,
        tuple(expanded_models),
        tuple(expanded_labels),
        expanded_das_member,
        expanded_colors,
        expanded_linestyles,
    )


def build_experiment_axis_leadtime_curves(
    entries: Sequence[tuple[str, xr.DataArray]],
    *,
    lead_values: Sequence[str | int | float],
    period_dim: str,
    period_value: str,
    leadtime_dim: str,
    leadtime_unit: str,
    sort_numeric: bool,
    color_mode: ColorMode = "shades",
    shade_range: tuple[float, float] = (0.4, 1.0),
) -> tuple[
    list[xr.DataArray],
    tuple[str, ...],
    tuple[str, ...],
    dict[str, Color],
]:
    """Build one experiment-axis curve per lead time, with consistent styling."""
    default_colors = matplotlib.rcParams[
        "axes.prop_cycle"
    ].by_key()["color"]

    leadtime_colors = get_leadtime_colors(
        len(lead_values),
        color_mode=color_mode,
        base_color=default_colors[0],
        shade_range=shade_range,
    )

    unit = leadtime_unit[:1].upper() if leadtime_unit else ""

    das: list[xr.DataArray] = []
    models: list[str] = []
    labels: list[str] = []
    colors: dict[str, Color] = {}

    for index, lead in enumerate(lead_values):
        model = f"leadtime_{index}"
        label = f"{lead}{unit}"

        das.append(
            build_experiment_axis_da(
                entries,
                period_dim=period_dim,
                period_value=period_value,
                leadtime_dim=leadtime_dim,
                leadtime_value=lead,
                sort_numeric=sort_numeric,
            )
        )

        models.append(model)
        labels.append(label)
        colors[model] = leadtime_colors[index]

    return das, tuple(models), tuple(labels), colors


def build_experiment_axis_da(
    entries: Sequence[tuple[str, xr.DataArray]],
    *,
    period_dim: str,
    period_value,
    leadtime_dim: str,
    leadtime_value,
    sort_numeric: bool = True,
) -> xr.DataArray:

    selected = []

    for label, da in entries:
        current = (
            da.sel({
                period_dim: period_value,
                leadtime_dim: leadtime_value,
            })
            .squeeze(drop=True)
        )

        if "neural_member" in current.dims:
            if NEURAL_SPREAD == "std":
                center = current.mean("neural_member", skipna=True)
                variability = current.std("neural_member", skipna=True)
                lower, upper = center - variability, center + variability
            elif NEURAL_SPREAD == "minmax":
                center = current.mean("neural_member", skipna=True)
                lower = current.min("neural_member", skipna=True)
                upper = current.max("neural_member", skipna=True)
            else:
                raise ValueError(f"Unsupported NEURAL_SPREAD={NEURAL_SPREAD!r}")
            current = center
        else:
            lower = upper = xr.full_like(current, np.nan)

        if current.size != 1:
            raise ValueError(
                f"Expected one scalar for experiment {label!r}, "
                f"got dims={current.dims}, shape={current.shape}."
            )

        selected.append((
            label,
            current,
            float(lower),
            float(upper),
        ))

    if sort_numeric:
        selected.sort(
            key=lambda item: float(
                item[0].strip().split(maxsplit=1)[0]
            )
        )

    result = xr.concat(
        [
            da.expand_dims(experiment=[label])
            for label, da, _, _ in selected
        ],
        dim="experiment",
    )

    return result.assign_coords(
        neural_band_lower=(
            "experiment",
            [lower for _, _, lower, _ in selected],
        ),
        neural_band_upper=(
            "experiment",
            [upper for _, _, _, upper in selected],
        ),
    )


if __name__ == "__main__":
    main()
