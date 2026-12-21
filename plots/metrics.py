
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import xarray as xr
from earthml import (
    ClimPeriod,
    LeadtimeUnit,
    Settings,
    TimeRangeSplit,
    get_and_subset_datasets,
)
from earthml.base.datasets import select_time_range
from earthml.metrics import (
    ImprovementUnit,
    LeadtimeAgg,
    MetricKind,
    NeuralAgg,
    PeriodReference,
    build_metric_improvements,
    calculate_save_and_subset_climatologies,
    get_metrics,
    get_required_improvement_metrics,
    groupby_period,
    is_deterministic,
    is_probabilistic,
    stack_hour_clim,
)

# ==========================================================
# Definitions
# ==========================================================

ModelName = Literal["fc", "clim-fc", "mlfc"]

ModelComparison = tuple[ModelName, ModelName]

TimeRange = tuple[str, str] | TimeRangeSplit

SpatialRange = tuple[float, float] | None


@dataclass
class MetricDatasets:
    an: xr.Dataset
    an_clim: xr.Dataset | None

    models: dict[ModelName, xr.Dataset]
    climatologies: dict[ModelName, xr.Dataset | None]

    time_range: tuple[str, str]
    clim_time_range: tuple[str, str]

    lat_range: SpatialRange
    lon_range: SpatialRange

    time_dim: str
    leadtime_dim: str
    realization_dim: str | None

    clim_period: ClimPeriod
    leadtime_unit: LeadtimeUnit
    leadtimes: list[int | float]


# ==========================================================
# Selection helpers
# ==========================================================

def get_required_models(
    models: Sequence[ModelName],
    comparisons: Sequence[ModelComparison] = (),
) -> tuple[ModelName, ...]:
    """Return all models required for plotting and comparisons."""

    return tuple(dict.fromkeys([
        *models,
        *(model for pair in comparisons for model in pair),
    ]))


def get_selected_leadtimes(
    s: Settings,
    leadtimes: Sequence[int | float] | None = None,
) -> list[int | float]:
    selected = list(
        s.leadtimes if leadtimes is None else leadtimes
    )

    if not selected:
        raise ValueError("No leadtimes selected.")

    missing = set(selected) - set(s.leadtimes)

    if missing:
        raise ValueError(
            f"Requested leadtimes {sorted(missing)} are unavailable "
            f"for {s.output_name}. "
            f"Available leadtimes: {list(s.leadtimes)}"
        )

    return selected


def resolve_spatial_range(
    s: Settings,
    lat_range: SpatialRange = None,
    lon_range: SpatialRange = None,
) -> tuple[SpatialRange, SpatialRange]:
    region = s.region or {}

    return (
        region.get("lat") if lat_range is None else lat_range,
        region.get("lon") if lon_range is None else lon_range,
    )


def resolve_inference_selection(
    s: Settings,
    time_range: TimeRange,
    inference_period: TimeRange | None = None,
) -> tuple[tuple[str, str], Path | None]:

    valid_time_range = select_time_range(s, time_range)

    if inference_period is None:
        return valid_time_range, None

    inference_range = select_time_range(s, inference_period)

    if time_range in ("test", "full"):
        valid_time_range = inference_range

    requested_start, requested_end = map(
        pd.Timestamp,
        valid_time_range,
    )

    inference_start, inference_end = map(
        pd.Timestamp,
        inference_range,
    )

    if not (
        inference_start <= requested_start
        <= requested_end <= inference_end
    ):
        raise ValueError(
            "Requested time range is not covered by inference results:\n"
            f"Requested: {valid_time_range}\n"
            f"Inference: {inference_range}"
        )

    start, end = inference_range

    mlfc_path = (
        s.exp_dir
        / "inference"
        / f"{start}_{end}"
        / "test_corrected.zarr"
    )

    if not mlfc_path.exists():
        raise FileNotFoundError(
            f"Inference results not found: {mlfc_path}"
        )

    return valid_time_range, mlfc_path


# ==========================================================
# Dataset preparation helpers
# ==========================================================

def assign_corrected_leadtimes(
    ds: xr.Dataset | None,
    s: Settings,
) -> xr.Dataset | None:
    """Assign configured leadtimes to a corrected forecast store."""

    if ds is None:
        return None

    leadtime_dim = ds.earthml.guessed_dims.leadtime

    if leadtime_dim is None:
        raise ValueError(
            "Could not determine corrected forecast leadtime dimension."
        )

    if ds.sizes[leadtime_dim] != len(s.leadtimes):
        raise ValueError(
            f"Corrected forecast has {ds.sizes[leadtime_dim]} leadtimes, "
            f"but the configuration specifies {len(s.leadtimes)}."
        )

    return ds.assign_coords({
        leadtime_dim: s.leadtimes,
    })


def subset_leadtimes(
    ds: xr.Dataset | None,
    leadtimes: Sequence[int | float],
) -> xr.Dataset | None:

    if ds is None:
        return None

    leadtime_dim = ds.earthml.guessed_dims.leadtime

    if leadtime_dim is None:
        raise ValueError(
            f"Could not determine leadtime dimension: {dict(ds.sizes)}"
        )

    return ds.sel({
        leadtime_dim: list(leadtimes),
    })


def align_evaluation_datasets(
    fc: xr.Dataset,
    an: xr.Dataset,
    mlfc: xr.Dataset | None,
    *,
    evaluation_times: pd.Index | None = None,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset | None]:
    """
    Align evaluation datasets to explicitly selected timestamps.

    If no timestamps are provided, use the MLFC timestamps when
    available. Otherwise, use the intersection of FC and AN times.
    """

    time_dim = fc.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(
            "Could not determine forecast time dimension."
        )

    datasets = {
        "fc": fc,
        "an": an,
    }

    if mlfc is not None:
        datasets["mlfc"] = mlfc

    for name, ds in datasets.items():
        if time_dim not in ds.indexes:
            raise ValueError(
                f"Dataset {name!r} has no indexed {time_dim!r} coordinate."
            )

        if not ds.indexes[time_dim].is_unique:
            raise ValueError(
                f"Dataset {name!r} contains duplicate evaluation timestamps."
            )

    if evaluation_times is None:
        if mlfc is not None:
            evaluation_times = mlfc.indexes[time_dim]
        else:
            evaluation_times = fc.indexes[time_dim].intersection(
                an.indexes[time_dim]
            )

    if not evaluation_times.is_unique:
        raise ValueError(
            "Requested evaluation timestamps contain duplicates."
        )

    if len(evaluation_times) == 0:
        raise ValueError("No common evaluation timestamps.")

    for name, ds in datasets.items():
        missing = evaluation_times.difference(
            ds.indexes[time_dim]
        )

        if len(missing):
            raise ValueError(
                f"{name} is missing {len(missing)} evaluation timestamps; "
                f"first: {missing[0]}"
            )

    fc = fc.sel({time_dim: evaluation_times})
    an = an.sel({time_dim: evaluation_times})

    if mlfc is not None:
        mlfc = mlfc.sel({time_dim: evaluation_times})

    return fc, an, mlfc


# ==========================================================
# Climatological baseline
# ==========================================================

def build_climatological_forecast(
    s: Settings,
    *,
    fc: xr.Dataset,
    fc_clim: xr.Dataset,
    an_clim: xr.Dataset,
    clim_period: ClimPeriod,
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Construct the conventional climatologically corrected forecast
    and its corresponding analysis-based climatology.

    FC_clim_corrected = FC - FC_clim + AN_clim
    """

    time_dim = fc.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(
            "Could not determine forecast time dimension."
        )

    fc_da = fc[s.var_fc]

    fc_clim_da = stack_hour_clim(
        fc_clim[s.var_fc],
        clim_period,
    )

    an_clim_da = stack_hour_clim(
        an_clim[s.var_an],
        clim_period,
    )

    fc_anom_da = (
        groupby_period(
            fc_da,
            time_dim,
            clim_period,
        )
        - fc_clim_da
    )

    clim_fc_da = (
        groupby_period(
            fc_anom_da,
            time_dim,
            clim_period,
        )
        + an_clim_da
    )

    clim_fc = clim_fc_da.to_dataset(
        name=s.var_fc,
    )

    # ----------------------------------------------------------
    # Climatology of the corrected forecast
    # ----------------------------------------------------------

    clim_fc_clim = an_clim[[s.var_an]]

    if s.var_an != s.var_fc:
        clim_fc_clim = clim_fc_clim.rename({
            s.var_an: s.var_fc,
        })

    realization_dim = fc.earthml.guessed_dims.realization

    if (
        realization_dim is not None
        and realization_dim in fc.dims
        and realization_dim not in clim_fc_clim.dims
    ):
        clim_fc_clim = clim_fc_clim.expand_dims({
            realization_dim: fc[realization_dim],
        })

    return clim_fc, clim_fc_clim


# ==========================================================
# Prepare metric datasets
# ==========================================================

def prepare_metric_datasets(
    s: Settings,
    *,
    time_range: TimeRange = "test",
    load_climatologies: bool = True,
    clim_time_range: TimeRange = "train",
    inference_period: TimeRange | None = None,
    leadtimes: Sequence[int | float] | None = None,
    lat_range: SpatialRange = None,
    lon_range: SpatialRange = None,
    clim_period: ClimPeriod | None = None,
    clim_rolling_window: int | None = None,
    interpolate: bool | None = None,
    build_analysis: bool = True,
    recalculate_climatology: bool = False,
    models: Sequence[ModelName] = ("fc", "clim-fc", "mlfc"),
    evaluation_times: pd.Index | None = None,
    align_to_mlfc: bool = True,
) -> MetricDatasets:

    # ----------------------------------------------------------
    # Resolve configuration
    # ----------------------------------------------------------

    models = get_required_models(models)

    if not models:
        raise ValueError("No models requested.")

    leadtime_unit = LeadtimeUnit(s.leadtime_unit)

    clim_period = (
        s.clim_period
        if clim_period is None
        else clim_period
    )

    interpolate = (
        s.interpolate_analysis
        if interpolate is None
        else interpolate
    )

    selected_leadtimes = get_selected_leadtimes(
        s,
        leadtimes,
    )

    valid_time_range, mlfc_path = resolve_inference_selection(
        s,
        time_range,
        inference_period,
    )

    valid_clim_time_range = select_time_range(
        s,
        clim_time_range,
    )

    valid_lat_range, valid_lon_range = resolve_spatial_range(
        s,
        lat_range,
        lon_range,
    )

    # ----------------------------------------------------------
    # Load physical datasets
    # ----------------------------------------------------------

    fc, an, mlfc = get_and_subset_datasets(
        s,
        leadtime_units=leadtime_unit,
        lat_range=valid_lat_range,
        lon_range=valid_lon_range,
        time_range=valid_time_range,
        interpolate=interpolate,
        build_analysis=build_analysis,
        mlfc_path=mlfc_path,
    )

    mlfc = assign_corrected_leadtimes(
        mlfc,
        s,
    )

    if "mlfc" in models and mlfc is None:
        raise ValueError(
            f"MLFC dataset unavailable for {s.output_name}."
        )

    # ----------------------------------------------------------
    # Align evaluation timestamps
    # ----------------------------------------------------------

    if align_to_mlfc or "mlfc" in models:
        fc, an, mlfc = align_evaluation_datasets(
            fc,
            an,
            mlfc,
            evaluation_times=evaluation_times,
        )

    else:
        fc, an, _ = align_evaluation_datasets(
            fc,
            an,
            None,
            evaluation_times=evaluation_times,
        )

    time_dim = fc.earthml.guessed_dims.time
    leadtime_dim = fc.earthml.guessed_dims.leadtime
    realization_dim = fc.earthml.guessed_dims.realization

    if time_dim is None or leadtime_dim is None:
        raise ValueError(
            "Could not determine time and leadtime dimensions."
        )

    print(
        f"Evaluation timestamps for {s.output_name}: "
        f"{fc.sizes[time_dim]}"
    )

    # ----------------------------------------------------------
    # Load climatologies
    # ----------------------------------------------------------

    if "clim-fc" in models and not load_climatologies:
        raise ValueError("The climatological forecast requires climatologies")

    fc_clim = None
    an_clim = None
    mlfc_clim = None

    if load_climatologies:
        fc_clim, an_clim, mlfc_clim = (
            calculate_save_and_subset_climatologies(
                s,
                leadtime_units=leadtime_unit,
                force=recalculate_climatology,
                clim_period=clim_period,
                rolling_window=clim_rolling_window,
                rolling_center=True,
                rolling_min_periods=1,
                lat_range=valid_lat_range,
                lon_range=valid_lon_range,
                time_range=valid_clim_time_range,
                interpolate=interpolate,
                build_analysis=build_analysis,
                include_mlfc="mlfc" in models,
            )
        )

        mlfc_clim = assign_corrected_leadtimes(
            mlfc_clim,
            s,
        )

        if "mlfc" in models and mlfc_clim is None:
            raise ValueError(
                f"MLFC climatology unavailable for {s.output_name}."
            )

    # ----------------------------------------------------------
    # Leadtime selection
    # ----------------------------------------------------------

    fc = fc.sel({
        leadtime_dim: selected_leadtimes,
    })

    an = an.sel({
        leadtime_dim: selected_leadtimes,
    })

    fc_clim = subset_leadtimes(
        fc_clim,
        selected_leadtimes,
    )

    an_clim = subset_leadtimes(
        an_clim,
        selected_leadtimes,
    )

    mlfc = subset_leadtimes(
        mlfc,
        selected_leadtimes,
    )

    mlfc_clim = subset_leadtimes(
        mlfc_clim,
        selected_leadtimes,
    )

    # ----------------------------------------------------------
    # Prepare requested models
    # ----------------------------------------------------------

    model_datasets: dict[ModelName, xr.Dataset] = {}
    model_climatologies: dict[ModelName, xr.Dataset | None] = {}

    if "fc" in models:
        model_datasets["fc"] = fc
        model_climatologies["fc"] = fc_clim

    if "clim-fc" in models:
        if fc_clim is None or an_clim is None:
            raise ValueError("Missing climatologies for climatological forecast")

        clim_fc, clim_fc_clim = (
            build_climatological_forecast(
                s,
                fc=fc,
                fc_clim=fc_clim,
                an_clim=an_clim,
                clim_period=clim_period,
            )
        )

        model_datasets["clim-fc"] = clim_fc
        model_climatologies["clim-fc"] = clim_fc_clim

    if "mlfc" in models and mlfc is not None:
        model_datasets["mlfc"] = mlfc
        model_climatologies["mlfc"] = mlfc_clim

    # get_metrics uses a single variable name for FC and AN
    if s.var_an != s.var_fc:
        an = an.rename({
            s.var_an: s.var_fc,
        })

        if an_clim is not None:
            an_clim = an_clim.rename({
                s.var_an: s.var_fc,
            })

    return MetricDatasets(
        an=an,
        an_clim=an_clim,
        models=model_datasets,
        climatologies=model_climatologies,
        time_range=valid_time_range,
        clim_time_range=valid_clim_time_range,
        lat_range=valid_lat_range,
        lon_range=valid_lon_range,
        time_dim=time_dim,
        leadtime_dim=leadtime_dim,
        realization_dim=realization_dim,
        clim_period=clim_period,
        leadtime_unit=leadtime_unit,
        leadtimes=selected_leadtimes,
    )


# ==========================================================
# Metric calculation
# ==========================================================

def calculate_model_metrics(
    s: Settings,
    datasets: MetricDatasets,
    *,
    metrics: Sequence[str],
    metric_kind: MetricKind,
    leadtime_agg: LeadtimeAgg = "single",
    leadtime_agg_coord: str = "leadtime_seasonal",
    period_reference: PeriodReference = "init",
    period_dim: str | None = None,
    periods_requested: Sequence[str] | str | None = None,
    orography_path: Path | None = None,
    neural_agg: NeuralAgg = "member",
    deterministic_realization_agg: bool = True,
    include_improvement_metrics: bool = True,
    improvement_units: tuple[ImprovementUnit, ...] | None = None,
    align: bool = False,
    fair_correction: bool = False,
) -> dict[ModelName, xr.Dataset]:

    requested_metrics = list(metrics)

    if include_improvement_metrics:
        requested_metrics = get_required_improvement_metrics(
            requested_metrics,
            improvement_units=improvement_units,
        )

    deterministic_metrics = [
        metric
        for metric in requested_metrics
        if is_deterministic(metric)
    ]

    probabilistic_metrics = [
        metric
        for metric in requested_metrics
        if is_probabilistic(metric)
    ]

    metrics_by_model: dict[ModelName, xr.Dataset] = {}

    for model, ds in datasets.models.items():

        # ------------------------------------------------------
        # Deterministic and probabilistic metrics
        # ------------------------------------------------------

        results: list[xr.Dataset] = []

        for selected_metrics, realization_agg in (
            (
                deterministic_metrics,
                deterministic_realization_agg,
            ),
            (
                probabilistic_metrics,
                False,
            ),
        ):
            if not selected_metrics:
                continue

            print(
                f"Calculate {model} {metric_kind} metrics: "
                f"{selected_metrics}"
            )

            result = get_metrics(
                an=datasets.an,
                fc=ds,
                var=s.var_fc,
                metric_kind=metric_kind,
                leadtime_agg=leadtime_agg,
                realization_agg=realization_agg,
                neural_agg=neural_agg,
                an_clim=datasets.an_clim,
                fc_clim=datasets.climatologies[model],
                orography_path=orography_path,
                metrics=selected_metrics,
                leadtime_windows=s.seasonal_leadtime_windows,
                leadtime_agg_coord=leadtime_agg_coord,
                clim_period=datasets.clim_period,
                period_reference=period_reference,
                period_dim=period_dim,
                periods_requested=periods_requested,
                leadtime_unit=datasets.leadtime_unit,
                align=align,
                fair_correction=fair_correction,
            )

            results.append(result)

        metrics_by_model[model] = (
            xr.merge(results)
            if results
            else xr.Dataset()
        )

    return metrics_by_model


# ==========================================================
# Model comparisons
# ==========================================================

def calculate_metric_comparisons(
    metrics_by_model: dict[ModelName, xr.Dataset],
    *,
    metrics: Sequence[str],
    comparisons: Sequence[ModelComparison],
    improvement_units: tuple[ImprovementUnit, ...] | None = None,
) -> dict[
    ModelComparison,
    dict[str, dict[str, xr.DataArray]],
]:
    """
    Return model improvements indexed by:

        comparison -> metric -> improvement model name
    """

    results: dict[
        ModelComparison,
        dict[str, dict[str, xr.DataArray]],
    ] = {}

    for baseline_model, target_model in comparisons:

        if baseline_model == target_model:
            raise ValueError(
                f"Cannot compare model {baseline_model!r} with itself."
            )

        if (
            baseline_model not in metrics_by_model
            or target_model not in metrics_by_model
        ):
            raise ValueError(
                f"Unavailable comparison: "
                f"{baseline_model} -> {target_model}"
            )

        baseline = metrics_by_model[baseline_model]
        target = metrics_by_model[target_model]

        comparison = (baseline_model, target_model)

        results[comparison] = {}

        for metric in metrics:
            if metric not in baseline or metric not in target:
                continue

            improvements = build_metric_improvements(
                baseline,
                target,
                metric=metric,
                baseline_model=baseline_model,
                target_model=target_model,
                improvement_units=improvement_units,
            )

            if improvements:
                results[comparison][metric] = improvements

    return results
