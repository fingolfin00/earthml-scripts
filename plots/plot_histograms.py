from pathlib import Path

from selection import configure_matplotlib, get_selection

configure_matplotlib()

import pandas as pd
import xarray as xr

from earthml import ClimPeriod, Settings
from earthml.metrics import LeadtimeAgg, PeriodReference
from earthml.plots import lead_label, plot_rank_histogram, safe_label

from metrics import (
    ClimatologyAlignment,
    MetricDatasets,
    ModelName,
    TimeRange,
    calculate_model_metrics,
    get_climatology_times,
    initialization_times_hash,
    prepare_metric_datasets,
)

# ==========================================================
# Plot settings
# ==========================================================

PLOT_MODELS: tuple[ModelName, ...] = (
    "fc",
    # "clim-fc",
    "mlfc",
)

REGENERATE_PLOTS = True

PLOT_TITLE = True
PLOT_LABELS = True
TITLE_SIZE = None
LABEL_SIZE = 14
TICK_SIZE = 12
DPI = 200
FIGSIZE = (8, 4.8)

# None -> pool rank counts across neural members.
NEURAL_MEMBER: int | None = None

# ==========================================================
# Data processing
# ==========================================================

INTERPOLATE: bool | None = None
BUILD_ANALYSIS = True
RECALCULATE_CLIMATOLOGY = False

# ==========================================================
# Climatology
# ==========================================================

CLIM_TIME_RANGE: TimeRange = "train_val"

CLIMATOLOGY_ALIGNMENT: ClimatologyAlignment = "common"
# CLIMATOLOGY_ALIGNMENT = "experiment"
# CLIMATOLOGY_ALIGNMENT = "strict"

CLIM_PERIOD: ClimPeriod | None = ClimPeriod.MONTH
CLIM_ROLLING_WINDOW = None
# CLIM_PERIOD = ClimPeriod.DAYOFYEAR_HOUR
# CLIM_ROLLING_WINDOW = 31

PERIOD_REFERENCE: PeriodReference = "init"

# ==========================================================
# Time selection
# ==========================================================

TIME_RANGE: TimeRange = "test"
# TIME_RANGE = ("2018-01-01", "2022-12-31")
INFERENCE_PERIOD: TimeRange | None = None

PERIODS_REQUESTED = [
    # "01",
    # "02",
    # "03",
    # "04",
    # "05",
    # "06",
    # "07",
    # "08",
    # "09",
    # "10",
    # "11",
    # "12",
    "all",
]

# ==========================================================
# Leadtime selection and aggregation
# ==========================================================

LEADTIMES: list[int] | None = None
LEADTIME_AGG_MODE: LeadtimeAgg = "single"
# "single", "aggregated", "seasonal_window"

# ==========================================================
# Metrics
# ==========================================================

METRICS = [
    "rank_histogram",
    # "rank_histogram_anom",
]

# ==========================================================
# Spatial subset
# ==========================================================

LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None

# ==========================================================
# Validation and selection
# ==========================================================

def requires_climatologies() -> bool:
    return (
        "rank_histogram_anom" in METRICS
        or "clim-fc" in PLOT_MODELS
    )


def validate_configuration() -> None:
    if not PLOT_MODELS or len(set(PLOT_MODELS)) != len(PLOT_MODELS):
        raise ValueError("Select one or more distinct plot models.")

    if not METRICS or not set(METRICS) <= {
        "rank_histogram", "rank_histogram_anom",
    }:
        raise ValueError("Select rank_histogram and/or rank_histogram_anom.")

    if PERIOD_REFERENCE == "valid" and LEADTIME_AGG_MODE == "aggregated":
        raise ValueError(
            "Valid-time grouping requires single or seasonal_window leadtimes."
        )

    if not PERIODS_REQUESTED:
        raise ValueError("No periods requested.")


def select_histogram(
    da: xr.DataArray,
    *,
    period_dim: str,
    period_value: object,
    leadtime_dim: str,
    lead_value: object,
    model: ModelName,
) -> xr.DataArray:
    """Select a single period and leadtime before the renderer pools counts."""

    da = da.sel({
        period_dim: period_value,
        leadtime_dim: lead_value,
    })

    if NEURAL_MEMBER is not None and "neural_member" in da.dims:
        if NEURAL_MEMBER not in da["neural_member"].values:
            raise ValueError(
                f"Neural member {NEURAL_MEMBER} is unavailable for {model}."
            )

        da = da.sel(neural_member=NEURAL_MEMBER, drop=True)

    if "rank" not in da.dims:
        raise ValueError(f"Missing rank dimension for {model}: {da.dims}")

    return da

# ==========================================================
# Plotting
# ==========================================================

def plot_histograms(
    s: Settings,
    datasets: MetricDatasets,
    histograms_by_model: dict[ModelName, xr.Dataset],
    *,
    period_dim: str,
    leadtime_dim: str,
) -> int:
    saved = 0

    clim_label = safe_label(datasets.clim_time_range)

    clim_times_hash = initialization_times_hash(
        datasets.climatology_times
    )

    if clim_times_hash is not None:
        clim_label += f"_th{clim_times_hash}"

    for metric in METRICS:
        available_models = [
            model
            for model in PLOT_MODELS
            if model in histograms_by_model
            and metric in histograms_by_model[model]
        ]

        if len(available_models) != len(PLOT_MODELS):
            missing = set(PLOT_MODELS) - set(available_models)
            print(f"Skipping {metric}: unavailable for {sorted(missing)}")
            continue

        reference = histograms_by_model[available_models[0]][metric]

        for period_value in reference[period_dim].values:
            if str(period_value) not in PERIODS_REQUESTED:
                continue

            for lead_value in reference[leadtime_dim].values:
                label = safe_label(lead_label(reference, lead_value, leadtime_dim))

                common_path = (
                    Path("histograms")
                    / safe_label(period_dim)
                    / safe_label(str(period_value))
                    / (
                        f"time_{safe_label(datasets.time_range)}"
                        f"_lat_{safe_label(datasets.lat_range)}"
                        f"_lon_{safe_label(datasets.lon_range)}"
                    )
                    / metric
                    / LEADTIME_AGG_MODE
                )

                if (
                    metric == "rank_histogram_anom"
                    or "clim-fc" in PLOT_MODELS
                ):
                    common_path /= f"clim_{clim_label}"

                member_suffix = (
                    f"_neural{NEURAL_MEMBER}"
                    if NEURAL_MEMBER is not None
                    else ""
                )

                filename = (
                    f"{s.var_fc}_{metric}_{'-'.join(available_models)}"
                    f"_lead_{label}{member_suffix}.png"
                )

                out_file = s.plot_dir / common_path / filename

                if out_file.exists() and not REGENERATE_PLOTS:
                    continue

                histogram_das = [
                    select_histogram(
                        histograms_by_model[model][metric],
                        period_dim=period_dim,
                        period_value=period_value,
                        leadtime_dim=leadtime_dim,
                        lead_value=lead_value,
                        model=model,
                    )
                    for model in available_models
                ]

                # The renderer accepts date-only strings for its title.
                title_time_range = tuple(
                    pd.Timestamp(value).strftime("%Y-%m-%d")
                    for value in datasets.time_range
                )

                print(f"Saving histogram {out_file}")

                plot_rank_histogram(
                    histogram_das,
                    var=s.var_fc,
                    metric=metric,
                    models=available_models,
                    start_period=str(period_value),
                    out_file=out_file,
                    time_range=title_time_range,
                    plot_title=PLOT_TITLE,
                    plot_labels=PLOT_LABELS,
                    title_size=TITLE_SIZE,
                    label_size=LABEL_SIZE,
                    tick_size=TICK_SIZE,
                    figsize=FIGSIZE,
                    dpi=DPI,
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
    datasets = prepare_metric_datasets(
        s,
        time_range=TIME_RANGE,
        load_climatologies=requires_climatologies(),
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
        models=PLOT_MODELS,
        climatology_times=climatology_times,
    )

    period_dim = f"{PERIOD_REFERENCE}_{datasets.clim_period.value}"
    leadtime_dim = (
        datasets.leadtime_dim
        if LEADTIME_AGG_MODE == "single"
        else "leadtime_seasonal"
    )

    print(f"Generate {LEADTIME_AGG_MODE} rank histograms for {s.output_name}")

    histograms_by_model = calculate_model_metrics(
        s,
        datasets,
        metrics=METRICS,
        metric_kind="scalar",
        leadtime_agg=LEADTIME_AGG_MODE,
        leadtime_agg_coord=leadtime_dim,
        period_reference=PERIOD_REFERENCE,
        period_dim=period_dim,
        periods_requested=PERIODS_REQUESTED,
        neural_agg="member",
        include_improvement_metrics=False,
        fair_correction=False,
    )

    return plot_histograms(
        s,
        datasets,
        histograms_by_model,
        period_dim=period_dim,
        leadtime_dim=leadtime_dim,
    )

# ==========================================================
# Main
# ==========================================================

def main() -> None:
    validate_configuration()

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
            if requires_climatologies() and "mlfc" in PLOT_MODELS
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
