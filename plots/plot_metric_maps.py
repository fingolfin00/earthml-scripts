import json
from hashlib import sha256
from pathlib import Path
from typing import Literal

from selection import (
    COMMON_PLOT_DIR,
    IMPROVEMENT_PLOT_CONFIG,
    OROGRAPHY_PATH,
    VARIABLE_PLOT_CONFIG,
    configure_matplotlib,
    get_selection,
)

configure_matplotlib()

import numpy as np
import pandas as pd
import xarray as xr

from configs.locations import CITY_LOCATIONS, SEA_LOCATIONS
from earthml import ClimPeriod, Settings
from earthml.metrics import (
    ImprovementUnit,
    LeadtimeAgg,
    get_metric_improvement_significance,
    is_deterministic,
)
from earthml.plots import lead_label, plot_metric_map, safe_label
from matplotlib.colors import Colormap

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

# ==========================================================
# Plot settings
# ==========================================================

METRIC_KIND: Literal["maps", "time_lon", "time_lat"] = "maps"
PLOT_TYPE: Literal["pcolormesh", "contourf"] = "contourf"

PLOT_TITLE = True
PLOT_LABELS = True
TITLE_SIZE = None
LABEL_SIZE = None
TICK_SIZE = None
DPI = 300

TITLE_STRFTIME = "%Y"
# TITLE_STRFTIME = "%m.%Y"

PLOT_MODELS: tuple[ModelName, ...] = (
    "fc",
    # "clim-fc",
    "mlfc",
)

REGENERATE_PLOTS = (
    # "fc",
    # "clim-fc",
    # "mlfc",
    "improvement",
)

# ==========================================================
# Model comparisons
# ==========================================================

MODEL_COMPARISONS: tuple[ModelComparison, ...] = (
    ("fc", "mlfc"),
    # ("mlfc", "clim-fc"),
    # ("fc", "clim-fc"),
)

IMPROVEMENT_UNITS: tuple[ImprovementUnit, ...] | None = None
# IMPROVEMENT_UNITS = ("%", "Δ", "normalized")

# None -> average metric maps across neural members after calculation.
# Set an explicit coordinate to plot a single neural member instead.
NEURAL_MEMBER: int | None = None

# ==========================================================
# Statistical significance
# ==========================================================

PLOT_SIGNIFICANCE = False
SIGNIFICANCE_N_BOOTSTRAP = 200
SIGNIFICANCE_BLOCK_SIZE = 1
SIGNIFICANCE_CONFIDENCE_LEVEL = 0.95
SIGNIFICANCE_SEED = 42
SIGNIFICANCE_STRIDE = 3
SIGNIFICANCE_SIZE = 2.0
SIGNIFICANCE_ALPHA = 0.6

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
# CLIM_PERIOD = ClimPeriod.DAYOFYEAR_HOUR
CLIM_ROLLING_WINDOW: int | None = None
# CLIM_ROLLING_WINDOW = 31
PERIOD_REFERENCE: Literal["init", "valid"] = "init"

# ==========================================================
# Regional boxes
# ==========================================================

LOCATIONS = SEA_LOCATIONS | CITY_LOCATIONS
PLOT_LOCATIONS: list[str] = [
    # "newyork",
    # "miami",
    # "chicago",
    # "denver",
    # "losangeles",
    # "seattle",
    # "houston",
    # "gulfstream",
    # "kuroshio",
    # "north_atlantic",
    # "equatorial_pacific",
    # "nino34",
]

# ==========================================================
# Time selection
# ==========================================================

TIME_RANGE: TimeRange = "test"
# TIME_RANGE = ("2018-01-01", "2022-12-31")

CLIM_TIME_RANGE: TimeRange = "train_val"
# CLIM_TIME_RANGE = "train"

CLIMATOLOGY_ALIGNMENT: ClimatologyAlignment = "common"
# CLIMATOLOGY_ALIGNMENT = "experiment"
# CLIMATOLOGY_ALIGNMENT = "strict"

INFERENCE_PERIOD: TimeRange | None = None
# INFERENCE_PERIOD = ("2025-01-01", "2025-10-10")

# ==========================================================
# Leadtime
# ==========================================================

LEADTIMES = None
# LEADTIMES: list[int] | None = [6]

# LEADTIME_AGG_MODE: LeadtimeAgg = "single"
LEADTIME_AGG_MODE: LeadtimeAgg = "aggregated"
# LEADTIME_AGG_MODE: LeadtimeAgg = "seasonal_window"

HOVMOLLER_TIME_AGG: ClimPeriod | None = ClimPeriod.MONTH

# ==========================================================
# Metrics
# ==========================================================

METRICS = [
    # Orography
    # "orography",
    # "orography_grad_mag",

    # Deterministic metrics - absolute fields
    "bias",
    # "mae",
    # "mse",
    "rmse",
    # "nrmse",
    # "r2",
    "corr",
    # "kendall_tau",
    # "fc_std",
    # "an_std",
    "std_ratio",
    # "fc_grad_mag",
    # "an_grad_mag",
    # "grad_rmse",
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
    # "r2_anom",
    # "acc",
    # "kendall_tau_anom",
    # "fc_anom_std",
    # "an_anom_std",
    # "std_ratio_anom",
    # "fc_anom_grad_mag",
    # "an_anom_grad_mag",
    # "grad_rmse_anom",
    # "mse_bias_component_anom",
    # "mse_std_component_anom",
    # "mse_corr_component_anom",
    # "crmse_anom",
    # "regression_slope_anom",

    # Event-based probabilistic metrics - absolute terciles
    # "brier_lower",
    # "brier_middle",
    # "brier_upper",
    # "roc_lower",
    # "roc_middle",
    # "roc_upper",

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

    # Ensemble / probabilistic metrics - anomaly fields
    # "ens_member_rmse_anom",
    # "mean_member_rmse_anom",
    # "spread_anom",
    # "spread_anom_skill_ratio",
    # "crps_anom",
    # "brier_anom_lower",
    # "brier_anom_middle",
    # "brier_anom_upper",
    # "roc_anom_lower",
    # "roc_anom_middle",
    # "roc_anom_upper",
]

# ==========================================================
# Spatial subset
# ==========================================================

LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None
# LAT_RANGE = (50, 25)
# LON_RANGE = (-130, -60)

# ==========================================================
# Configuration helpers
# ==========================================================

def validate_plot_configuration() -> None:
    if PERIOD_REFERENCE == "valid" and LEADTIME_AGG_MODE == "aggregated":
        raise ValueError("Valid-time grouping requires single or seasonal_window leadtimes.")

    if PLOT_SIGNIFICANCE and (METRIC_KIND != "maps" or PERIOD_REFERENCE != "init"):
        raise ValueError("Significance currently requires spatial maps grouped by initialization time.")

    if METRIC_KIND != "maps" and HOVMOLLER_TIME_AGG in {
        ClimPeriod.DAYOFYEAR_HOUR, ClimPeriod.DAY_HOUR, ClimPeriod.MONTH_HOUR,
    }:
        raise ValueError("Combined hour-period Hovmoller grouping is not supported.")

    if not METRICS:
        raise ValueError("No metrics selected.")


def get_highlighted_regions() -> list[dict]:
    return [
        {
            **LOCATIONS[name],
            "name": name.replace("_", " ").title(),
            "edgecolor": "black",
            "facecolor": "none",
            "linewidth": 3,
            "linestyle": "-",
        }
        for name in PLOT_LOCATIONS
    ]

# ==========================================================
# Metric representation
# ==========================================================

def prepare_plot_metrics(ds: xr.Dataset) -> xr.Dataset:
    """Apply representation-specific processing, not metric calculation."""

    if METRIC_KIND != "maps" and HOVMOLLER_TIME_AGG is not None:
        time_dim = ds.earthml.guessed_dims.time

        if time_dim is None or time_dim not in ds.dims:
            raise ValueError(f"Hovmoller metrics have no time dimension: {dict(ds.sizes)}")

        ds = ds.groupby(f"{time_dim}.{HOVMOLLER_TIME_AGG.value}").mean(
            time_dim,
            skipna=True,
            keep_attrs=True,
        )

    return ds


def select_neural_metric(da: xr.DataArray) -> xr.DataArray:
    if "neural_member" not in da.dims:
        return da

    if NEURAL_MEMBER is not None:
        return da.sel(neural_member=NEURAL_MEMBER, drop=True)

    return da.mean("neural_member", skipna=True, keep_attrs=True)

# ==========================================================
# Statistical significance
# ==========================================================

def calculate_significance(
    s: Settings,
    datasets: MetricDatasets,
    *,
    comparisons: dict[ModelComparison, dict[str, dict[str, xr.DataArray]]],
    leadtime_agg_coord: str,
    period_dim: str,
) -> dict[tuple[ModelName, ModelName, str], xr.DataArray]:
    if not PLOT_SIGNIFICANCE:
        return {}

    results: dict[tuple[ModelName, ModelName, str], xr.DataArray] = {}

    for (baseline, target), metrics in comparisons.items():
        fc = datasets.models[baseline]
        mlfc = datasets.models[target]
        fc_clim = datasets.climatologies[baseline]
        mlfc_clim = datasets.climatologies[target]

        # A bootstrap significance mask for a single forecast must not be
        # presented as significance of an average of neural-member metrics.
        if any("neural_member" in ds.dims for ds in (fc, mlfc, fc_clim, mlfc_clim)):
            if NEURAL_MEMBER is None:
                raise ValueError("Select NEURAL_MEMBER explicitly for ensemble significance maps.")

            fc, mlfc, fc_clim, mlfc_clim = (
                ds.sel(neural_member=NEURAL_MEMBER, drop=True)
                if "neural_member" in ds.dims else ds
                for ds in (fc, mlfc, fc_clim, mlfc_clim)
            )

        for metric in metrics:
            print(f"Get significance for {metric} ({baseline} -> {target})")

            result = get_metric_improvement_significance(
                an=datasets.an,
                fc=fc,
                mlfc=mlfc,
                var_fc=s.var_fc,
                var_an=s.var_fc,
                metric=metric,
                metric_kind="maps",
                leadtime_agg=LEADTIME_AGG_MODE,
                realization_agg=is_deterministic(metric),
                fc_clim=fc_clim,
                mlfc_clim=mlfc_clim,
                an_clim=datasets.an_clim,
                leadtime_windows=s.seasonal_leadtime_windows,
                leadtime_agg_coord=leadtime_agg_coord,
                clim_period=datasets.clim_period,
                period_dim=period_dim,
                periods_requested=PERIODS_REQUESTED,
                n_bootstrap=SIGNIFICANCE_N_BOOTSTRAP,
                block_size=SIGNIFICANCE_BLOCK_SIZE,
                confidence_level=SIGNIFICANCE_CONFIDENCE_LEVEL,
                seed=SIGNIFICANCE_SEED,
                align=False,
                fair_correction=False,
            )

            results[baseline, target, metric] = result["significant"]

    return results

# ==========================================================
# Output paths
# ==========================================================

def _cache_metadata_value(value: object) -> object:
    """Serialize plotting metadata without process-specific object addresses."""

    if isinstance(value, Colormap):
        return {
            "name": value.name,
            "colors": value(np.linspace(0.0, 1.0, value.N)).tolist(),
            "bad": value.get_bad().tolist(),
            "under": value.get_under().tolist(),
            "over": value.get_over().tolist(),
        }

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(f"Unsupported cache metadata value: {type(value).__name__}")


def reference_plot_key(
    s: Settings,
    datasets: MetricDatasets,
) -> str:
    """Separate shared reference plots with different evaluation support"""

    digest = sha256()
    metadata = (
        s.model_fc, s.model_an, s.var_fc, s.var_an,
        str(s.input_fc), str(s.input_an), str(OROGRAPHY_PATH),
        s.region_name, datasets.lat_range, datasets.lon_range,
        datasets.time_range, datasets.clim_time_range,
        initialization_times_hash(datasets.climatology_times),
        datasets.clim_period, CLIM_ROLLING_WINDOW,
        datasets.leadtime_unit, datasets.leadtimes,
        s.seasonal_leadtime_windows, s.lead_period_offset,
        s.interpolate_analysis if INTERPOLATE is None else INTERPOLATE,
        BUILD_ANALYSIS, PERIOD_REFERENCE, HOVMOLLER_TIME_AGG,
        PLOT_TYPE, PLOT_TITLE, PLOT_LABELS, TITLE_STRFTIME,
        TITLE_SIZE, LABEL_SIZE, TICK_SIZE, DPI, get_highlighted_regions(),
        VARIABLE_PLOT_CONFIG, IMPROVEMENT_PLOT_CONFIG,
    )
    digest.update(json.dumps(
        metadata,
        sort_keys=True,
        default=_cache_metadata_value,
    ).encode())

    # Hash actual coordinate values rather than just the requested time range
    reference_datasets = [datasets.an, datasets.an_clim]

    for model in ("fc", "clim-fc"):
        if model in datasets.models:
            reference_datasets.extend([
                datasets.models[model],
                datasets.climatologies[model],
            ])

    for ds in reference_datasets:
        for name in sorted(ds.coords, key=str):
            coord = ds[name]
            values = np.asarray(coord.values)
            digest.update(repr((name, coord.dims, values.shape, str(values.dtype))).encode())
            digest.update(
                repr(values.tolist()).encode()
                if values.dtype.kind == "O"
                else values.tobytes()
            )

    return digest.hexdigest()[:20]


def link_reference_plot(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        return

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_symlink():
        destination.unlink()
    elif destination.exists():
        # Do not destroy existing non-symlink plots from previous runs.
        print(f"WARNING: Keeping existing non-symlink plot: {destination}")
        return

    destination.symlink_to(source.resolve())

# ==========================================================
# Rendering
# ==========================================================

def render_metric_map(
    s: Settings,
    datasets: MetricDatasets,
    da: xr.DataArray,
    *,
    metric: str,
    plot_model: str,
    period_value: str | int,
    lead_value: object,
    leadtime_agg_coord: str,
    period_dim: str,
    out_file: Path,
    significance: xr.DataArray | None = None,
) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)

    plot_metric_map(
        da,
        var=s.var_fc,
        metric=metric,
        model=plot_model,
        start_period=period_value,
        lead_value=lead_value,
        out_file=out_file,
        time_range=datasets.time_range,
        leadtime_dim=leadtime_agg_coord,
        leadtime_units=datasets.leadtime_unit.value,
        period_dim=period_dim,
        clim_period=None if METRIC_KIND == "maps" else HOVMOLLER_TIME_AGG,
        var_plot_config=VARIABLE_PLOT_CONFIG,
        impro_plot_config=IMPROVEMENT_PLOT_CONFIG,
        plot_kind=METRIC_KIND,
        plot_type=PLOT_TYPE,
        plot_title=PLOT_TITLE,
        plot_labels=PLOT_LABELS,
        title_size=TITLE_SIZE,
        label_size=LABEL_SIZE,
        tick_size=TICK_SIZE,
        dpi=DPI,
        title_strftime=TITLE_STRFTIME,
        significance=significance,
        significance_stride=SIGNIFICANCE_STRIDE,
        significance_size=SIGNIFICANCE_SIZE,
        significance_alpha=SIGNIFICANCE_ALPHA,
        regions=get_highlighted_regions() if METRIC_KIND == "maps" else None,
    )


def plot_metric_fields(
    s: Settings,
    datasets: MetricDatasets,
    da: xr.DataArray,
    *,
    metric: str,
    plot_model: str,
    leadtime_agg_coord: str,
    period_dim: str,
    reference_key: str,
    comparison: ModelComparison | None = None,
    significance: xr.DataArray | None = None,
) -> int:
    is_improvement = comparison is not None
    shared = not is_improvement and plot_model in {"fc", "clim-fc"}
    regenerate = ("improvement" if is_improvement else plot_model) in REGENERATE_PLOTS
    has_neural_members = "neural_member" in da.dims

    da = select_neural_metric(da)

    for dim in (period_dim, leadtime_agg_coord):
        if dim not in da.dims:
            raise ValueError(f"Metric {metric!r} has no dimension {dim!r}: {da.dims}")

    saved = 0

    for period_value in da[period_dim].values:
        if str(period_value) not in PERIODS_REQUESTED:
            continue

        for lead_value in da[leadtime_agg_coord].values:
            label = safe_label(lead_label(da, lead_value, leadtime_agg_coord))

            common_path = (
                Path(METRIC_KIND)
                / "metrics"
                / safe_label(period_dim)
                / safe_label(period_value)
                / (
                    f"time_{safe_label(datasets.time_range)}"
                    f"_lat_{safe_label(LAT_RANGE)}"
                    f"_lon_{safe_label(LON_RANGE)}"
                )
                / metric
                / LEADTIME_AGG_MODE
            )

            clim_label = safe_label(
                datasets.clim_time_range
            )

            clim_times_hash = initialization_times_hash(
                datasets.climatology_times
            )

            if clim_times_hash is not None:
                clim_label += f"_th{clim_times_hash}"

            common_path /= f"clim_{clim_label}"

            # Distinguish new optional representations without changing the default map filename convention
            if METRIC_KIND != "maps":
                common_path /= f"time_agg_{safe_label(HOVMOLLER_TIME_AGG)}"

            if has_neural_members:
                common_path /= f"neural_{NEURAL_MEMBER if NEURAL_MEMBER is not None else 'metric_mean'}"

            filename = f"{s.var_fc}_{metric}_{plot_model}_lead_{label}.png"
            local_file = s.plot_dir / common_path / filename
            out_file = (
                COMMON_PLOT_DIR / reference_key / common_path / filename
                if shared else local_file
            )

            if not out_file.exists() or regenerate:
                if not shared and out_file.is_symlink():
                    out_file.unlink()

                render_metric_map(
                    s, datasets, da,
                    metric=metric,
                    plot_model=plot_model,
                    period_value=period_value,
                    lead_value=lead_value,
                    leadtime_agg_coord=leadtime_agg_coord,
                    period_dim=period_dim,
                    out_file=out_file,
                )
                saved += 1

            if shared:
                link_reference_plot(out_file, local_file)

            if significance is not None:
                significance_file = out_file.with_stem(f"{out_file.stem}_significance")

                if not significance_file.exists() or regenerate:
                    render_metric_map(
                        s, datasets, da,
                        metric=metric,
                        plot_model=plot_model,
                        period_value=period_value,
                        lead_value=lead_value,
                        leadtime_agg_coord=leadtime_agg_coord,
                        period_dim=period_dim,
                        out_file=significance_file,
                        significance=significance,
                    )
                    saved += 1

    return saved

# ==========================================================
# Experiment orchestration
# ==========================================================

def plot_experiment(
    s: Settings,
    *,
    climatology_times: pd.DatetimeIndex | None = None,
) -> int:
    required_models = get_required_models(
        PLOT_MODELS,
        MODEL_COMPARISONS,
    )

    datasets = prepare_metric_datasets(
        s,
        time_range=TIME_RANGE,
        clim_time_range=CLIM_TIME_RANGE,
        inference_period=INFERENCE_PERIOD,
        leadtimes=LEADTIMES,
        lat_range=LAT_RANGE,
        lon_range=LON_RANGE,
        clim_period=CLIM_PERIOD,
        clim_rolling_window=CLIM_ROLLING_WINDOW,
        interpolate=INTERPOLATE,
        build_analysis=BUILD_ANALYSIS,
        recalculate_climatology=RECALCULATE_CLIMATOLOGY,
        models=required_models,
        climatology_times=climatology_times,
    )

    leadtime_agg_coord = (
        datasets.leadtime_dim if LEADTIME_AGG_MODE == "single" else "leadtime_seasonal"
    )
    period_dim = f"{PERIOD_REFERENCE}_{datasets.clim_period.value}"

    if LEADTIME_AGG_MODE != "single" and not s.seasonal_leadtime_windows:
        raise ValueError(f"No seasonal leadtime windows for {s.output_name}")

    print(f"Generate {LEADTIME_AGG_MODE} {METRIC_KIND} for {s.output_name}")

    # ----------------------------------------------------------
    # Calculate metrics for all models before any comparisons
    # ----------------------------------------------------------

    metrics_by_model = calculate_model_metrics(
        s,
        datasets,
        metrics=METRICS,
        metric_kind=METRIC_KIND,
        leadtime_agg=LEADTIME_AGG_MODE,
        leadtime_agg_coord=leadtime_agg_coord,
        period_reference=PERIOD_REFERENCE,
        period_dim=period_dim,
        periods_requested=PERIODS_REQUESTED,
        orography_path=OROGRAPHY_PATH,
        improvement_units=IMPROVEMENT_UNITS,
    )

    # Preserve the original Hovmoller semantics: aggregate metrics before
    # calculating improvements, rather than average improvement ratios.
    metrics_by_model = {
        model: prepare_plot_metrics(ds)
        for model, ds in metrics_by_model.items()
    }

    comparisons = calculate_metric_comparisons(
        metrics_by_model,
        metrics=[m for m in METRICS if m not in {"rank_histogram", "rank_histogram_anom"}],
        comparisons=MODEL_COMPARISONS,
        improvement_units=IMPROVEMENT_UNITS,
    )

    significance_by_comparison = calculate_significance(
        s,
        datasets,
        comparisons=comparisons,
        leadtime_agg_coord=leadtime_agg_coord,
        period_dim=period_dim,
    )

    # ----------------------------------------------------------
    # Plot absolute metrics and improvements
    # ----------------------------------------------------------

    reference_key = (
        reference_plot_key(s, datasets)
        if any(model in {"fc", "clim-fc"} for model in PLOT_MODELS)
        else ""
    )
    saved = 0

    for model in PLOT_MODELS:
        ds = metrics_by_model[model]

        for metric in METRICS:
            if metric not in ds or metric in {"rank_histogram", "rank_histogram_anom"}:
                continue

            saved += plot_metric_fields(
                s, datasets, ds[metric],
                metric=metric,
                plot_model=model,
                leadtime_agg_coord=leadtime_agg_coord,
                period_dim=period_dim,
                reference_key=reference_key,
            )

    for comparison, metrics in comparisons.items():
        for metric, improvements in metrics.items():
            significance = significance_by_comparison.get((*comparison, metric))

            for plot_model, da in improvements.items():
                saved += plot_metric_fields(
                    s, datasets, da,
                    metric=metric,
                    plot_model=plot_model,
                    leadtime_agg_coord=leadtime_agg_coord,
                    period_dim=period_dim,
                    reference_key=reference_key,
                    comparison=comparison,
                    significance=significance,
                )

    return saved

# ==========================================================
# Main
# ==========================================================

def main() -> None:
    validate_plot_configuration()

    root, settings = get_selection()

    print(
        f"Found {len(settings)} matching "
        f"experiment(s) in {root}"
    )

    # ----------------------------------------------------------
    # Climatology timestamp selection
    # ----------------------------------------------------------

    required_models = get_required_models(
        PLOT_MODELS,
        MODEL_COMPARISONS,
    )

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
