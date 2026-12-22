from pathlib import Path
from typing import Literal

from selection import configure_matplotlib, get_selection

configure_matplotlib()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar

from earthml import ClimPeriod, Settings
from earthml.metrics import (
    LeadtimeAgg,
    MetricKind,
    PeriodReference,
    get_metrics,
    is_power,
)
from earthml.plots import lead_label, safe_label

from matplotlib.colors import LogNorm

from metrics import (
    MetricDatasets,
    ModelName,
    TimeRange,
    prepare_metric_datasets,
)


SpectrumType = Literal["spatial", "temporal", "zonal", "meridional"]

# ==========================================================
# Spectrum settings
# ==========================================================

SPECTRUM_TYPE: SpectrumType = "spatial"
# "spatial", "temporal", "zonal", "meridional"

PLOT_MODELS: tuple[ModelName, ...] = (
    "fc",
    # "clim-fc",
    "mlfc",
)

# True: spectrum of the physical ensemble mean.
# False: calculate member spectra, then average the spectra.
REALIZATION_AGG = True

# None: average spectra over neural members, after the FFT.
NEURAL_MEMBER: int | None = None

REGENERATE_PLOTS = True

# ==========================================================
# Plot settings
# ==========================================================

PLOT_TITLE = True
PLOT_LABELS = True
FIGSIZE_1D = (9, 6)
FIGSIZE_2D = (8, 7)
LINEWIDTH = 1.5
DPI = 200

# ==========================================================
# Data processing
# ==========================================================

INTERPOLATE: bool | None = None
BUILD_ANALYSIS = True
RECALCULATE_CLIMATOLOGY = False

# ==========================================================
# Climatology
# ==========================================================

CLIM_TIME_RANGE: TimeRange = "train"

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
    "all",
    # "01",
    # "12",
]

# ==========================================================
# Leadtime selection and aggregation
# ==========================================================

LEADTIMES: list[int] | None = None
LEADTIME_AGG_MODE: LeadtimeAgg = "single"
# "single", "aggregated", "seasonal_window"

# ==========================================================
# Power metrics
# ==========================================================

METRICS = [
    # Raw field spectra
    "fc_power_spectrum",
    "an_power_spectrum",

    # Spatial isotropic spectra
    "fc_isotropic_power_spectrum",
    "an_isotropic_power_spectrum",

    # FC / analysis power ratio
    "power_spectrum_ratio",

    # Anomaly spectra
    # "fc_anom_power_spectrum",
    # "an_anom_power_spectrum",
    # "fc_anom_isotropic_power_spectrum",
    # "an_anom_isotropic_power_spectrum",
    # "power_spectrum_ratio_anom",
]

# ==========================================================
# Spatial subset
# ==========================================================

LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None

# ConUS
# LAT_RANGE = (50, 25)
# LON_RANGE = (-130, -60)

# ==========================================================
# Spectral preparation
# ==========================================================

def get_power_metric_kind(spectrum_type: SpectrumType) -> MetricKind:
    """Select FFT dimensions through earthML's metric-kind API."""

    kinds: dict[SpectrumType, MetricKind] = {
        "spatial": "timeseries",  # latitude, longitude
        "temporal": "maps",       # time
        "zonal": "time_lat",      # longitude
        "meridional": "time_lon", # latitude
    }

    return kinds[spectrum_type]


def get_power_metrics() -> list[str]:
    """Exclude isotropic metrics for non-spatial transforms."""

    metrics = [
        metric
        for metric in dict.fromkeys(METRICS)
        if is_power(metric)
        and (SPECTRUM_TYPE == "spatial" or "isotropic" not in metric)
    ]

    if not metrics:
        raise ValueError(f"No power metrics selected for {SPECTRUM_TYPE!r}.")

    return metrics


def validate_configuration() -> None:
    get_power_metric_kind(SPECTRUM_TYPE)
    get_power_metrics()

    if not PLOT_MODELS or len(set(PLOT_MODELS)) != len(PLOT_MODELS):
        raise ValueError("Select one or more distinct plot models.")

    if not PERIODS_REQUESTED:
        raise ValueError("No periods requested.")

    if PERIOD_REFERENCE == "valid" and LEADTIME_AGG_MODE == "aggregated":
        raise ValueError(
            "Valid-time grouping requires single or seasonal_window leadtimes."
        )


def frequency_dims(da: xr.DataArray) -> list[str]:
    return [dim for dim in da.dims if dim.startswith("freq_")]


def reduce_non_spectral_dims(
    da: xr.DataArray,
    *,
    leadtime_dim: str,
    period_dim: str,
) -> xr.DataArray:
    """Average residual sample axes only after the FFT."""

    keep_dims = set(frequency_dims(da)) | {leadtime_dim, period_dim}
    reduce_dims = [dim for dim in da.dims if dim not in keep_dims]

    if reduce_dims:
        da = da.mean(reduce_dims, skipna=True)

    return da


def calculate_power_metrics(
    s: Settings,
    datasets: MetricDatasets,
    *,
    metrics: list[str],
    leadtime_dim: str,
    period_dim: str,
) -> dict[ModelName, xr.Dataset]:
    """Calculate spectra directly, including isotropic power metrics."""

    leadtime_windows = s.seasonal_leadtime_windows

    if LEADTIME_AGG_MODE != "single":
        selected = set(datasets.leadtimes)
        leadtime_windows = {
            name: leads
            for name, leads in (leadtime_windows or {}).items()
            if leads and set(leads) <= selected
        }

        if not leadtime_windows:
            raise ValueError("No complete seasonal leadtime windows selected.")

    spectra_by_model: dict[ModelName, xr.Dataset] = {}

    for model in PLOT_MODELS:
        print(f"Get {model} {SPECTRUM_TYPE} spectra")

        spectra = get_metrics(
            an=datasets.an,
            fc=datasets.models[model],
            var=s.var_fc,
            metric_kind=get_power_metric_kind(SPECTRUM_TYPE),
            leadtime_agg=LEADTIME_AGG_MODE,
            realization_agg=REALIZATION_AGG,
            neural_agg="member",
            an_clim=datasets.an_clim,
            fc_clim=datasets.climatologies[model],
            metrics=metrics,
            leadtime_windows=leadtime_windows,
            leadtime_agg_coord=leadtime_dim,
            clim_period=datasets.clim_period,
            period_reference=PERIOD_REFERENCE,
            period_dim=period_dim,
            periods_requested=PERIODS_REQUESTED,
            leadtime_unit=datasets.leadtime_unit,
            align=False,
            fair_correction=False,
        )

        reduced_vars = {}

        for metric, da in spectra.data_vars.items():
            if NEURAL_MEMBER is not None and "neural_member" in da.dims:
                if NEURAL_MEMBER not in da["neural_member"].values:
                    raise ValueError(
                        f"Neural member {NEURAL_MEMBER} is unavailable for {model}."
                    )

                da = da.sel(neural_member=NEURAL_MEMBER, drop=True)

            reduced_vars[metric] = reduce_non_spectral_dims(
                da,
                leadtime_dim=leadtime_dim,
                period_dim=period_dim,
            )

        spectra_by_model[model] = xr.Dataset(reduced_vars, attrs=spectra.attrs)

    return spectra_by_model

# ==========================================================
# Rendering
# ==========================================================

def plot_spectrum_1d(
    das: list[xr.DataArray],
    *,
    labels: list[str],
    out_file: Path,
    title: str,
    ratio: bool = False,
) -> None:
    if len(das) != len(labels):
        raise ValueError("Select the same number of spectra and labels.")

    fig, ax = plt.subplots(figsize=FIGSIZE_1D)

    try:
        for da, label in zip(das, labels, strict=True):
            freq_dims = frequency_dims(da)

            if len(freq_dims) != 1 or da.ndim != 1:
                raise ValueError(f"Expected a 1-D spectrum, got {da.dims}.")

            freq_dim = freq_dims[0]

            with ProgressBar():
                da = da.compute()

            x = np.asarray(da[freq_dim].values, dtype=float)
            y = np.asarray(da.values, dtype=float)

            # Omit zero and negative frequencies on the logarithmic axis.
            valid = np.isfinite(x) & np.isfinite(y) & (x > 0)

            if not ratio:
                valid &= y > 0

            ax.plot(x[valid], y[valid], linewidth=LINEWIDTH, label=label)

        ax.set_xscale("log")

        if ratio:
            ax.axhline(1.0, linewidth=1.0, linestyle="--", alpha=0.7)
        else:
            ax.set_yscale("log")

        if PLOT_LABELS:
            ax.set_xlabel("Frequency")
            ax.set_ylabel("Power ratio" if ratio else "Power spectral density")

        if PLOT_TITLE:
            ax.set_title(title)

        ax.grid(True, alpha=0.3)
        ax.legend()

        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_file, dpi=DPI, bbox_inches="tight")

    finally:
        plt.close(fig)


def plot_spectrum_2d(
    da: xr.DataArray,
    *,
    out_file: Path,
    title: str,
) -> None:
    freq_dims = frequency_dims(da)

    if len(freq_dims) != 2 or da.ndim != 2:
        raise ValueError(f"Expected a 2-D spectrum, got {da.dims}.")

    y_dim, x_dim = freq_dims

    with ProgressBar():
        da = da.compute()

    da = da.where(np.isfinite(da) & (da > 0))
    values = np.asarray(da.values)
    positive = values[np.isfinite(values)]

    if positive.size == 0:
        raise ValueError("2-D power spectrum contains no positive finite values.")

    vmin = float(positive.min())
    vmax = float(positive.max())

    if vmin == vmax:
        # Avoid a degenerate logarithmic color normalization.
        vmin /= 1.01
        vmax *= 1.01

    fig, ax = plt.subplots(figsize=FIGSIZE_2D)

    try:
        im = ax.pcolormesh(
            da[x_dim],
            da[y_dim],
            da.transpose(y_dim, x_dim),
            shading="auto",
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )

        if PLOT_LABELS:
            ax.set_xlabel(x_dim)
            ax.set_ylabel(y_dim)

        if PLOT_TITLE:
            ax.set_title(title)

        cb = fig.colorbar(im, ax=ax)

        if PLOT_LABELS:
            cb.set_label("Power spectral density")

        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_file, dpi=DPI, bbox_inches="tight")

    finally:
        plt.close(fig)

# ==========================================================
# Plot generation
# ==========================================================

def plot_power_metrics(
    s: Settings,
    datasets: MetricDatasets,
    spectra_by_model: dict[ModelName, xr.Dataset],
    *,
    metrics: list[str],
    leadtime_dim: str,
    period_dim: str,
) -> int:
    saved = 0
    suffix = "" if REALIZATION_AGG else "_member_spectra"

    if NEURAL_MEMBER is not None:
        suffix += f"_neural{NEURAL_MEMBER}"

    clim_label = safe_label(datasets.clim_time_range)

    clim_times_hash = initialization_times_hash(
        datasets.climatology_times
    )

    if clim_times_hash is not None:
        clim_label += f"_th{clim_times_hash}"

    for metric in metrics:
        missing = [
            model
            for model in PLOT_MODELS
            if metric not in spectra_by_model[model]
        ]

        if missing:
            print(f"Skipping {metric}: unavailable for {missing}")
            continue

        reference = spectra_by_model[PLOT_MODELS[0]][metric]

        for period_value in reference[period_dim].values:
            if str(period_value) not in PERIODS_REQUESTED:
                continue

            for lead_value in reference[leadtime_dim].values:
                label = safe_label(lead_label(reference, lead_value, leadtime_dim))

                selectors = {
                    period_dim: period_value,
                    leadtime_dim: lead_value,
                }

                das = [
                    spectra_by_model[model][metric].sel(selectors, drop=True)
                    for model in PLOT_MODELS
                ]

                n_freq = len(frequency_dims(das[0]))

                if any(
                    len(frequency_dims(da)) != n_freq or da.ndim != n_freq
                    for da in das
                ):
                    raise ValueError(f"Inconsistent spectral dimensions for {metric}.")

                common_path = (
                    s.plot_dir
                    / "spectra"
                    / SPECTRUM_TYPE
                    / safe_label(period_dim)
                    / safe_label(str(period_value))
                    / (
                        f"time_{safe_label(datasets.time_range)}"
                        f"_lat_{safe_label(datasets.lat_range)}"
                        f"_lon_{safe_label(datasets.lon_range)}"
                    )
                    / metric
                    / LEADTIME_AGG_MODE
                    / f"clim_{clim_label}"
                )

                if n_freq == 1:
                    filename = (
                        f"{s.var_fc}_{metric}_{'-'.join(PLOT_MODELS)}"
                        f"_lead_{label}{suffix}.png"
                    )
                    out_file = common_path / filename

                    if out_file.exists() and not REGENERATE_PLOTS:
                        continue

                    print(f"Saving 1-D spectrum {out_file}")

                    plot_spectrum_1d(
                        das,
                        labels=list(PLOT_MODELS),
                        out_file=out_file,
                        title=f"{s.var_fc} · {metric} · {SPECTRUM_TYPE} · lead={label}",
                        ratio=metric in {"power_spectrum_ratio", "power_spectrum_ratio_anom"},
                    )

                    saved += 1

                elif n_freq == 2:
                    for model, da in zip(PLOT_MODELS, das, strict=True):
                        filename = (
                            f"{s.var_fc}_{metric}_{model}"
                            f"_lead_{label}{suffix}.png"
                        )
                        out_file = common_path / filename

                        if out_file.exists() and not REGENERATE_PLOTS:
                            continue

                        print(f"Saving 2-D spectrum {out_file}")

                        plot_spectrum_2d(
                            da,
                            out_file=out_file,
                            title=f"{s.var_fc} · {metric} · {model} · lead={label}",
                        )

                        saved += 1

                else:
                    raise ValueError(
                        f"Unsupported spectral output for {metric!r}: {das[0].dims}"
                    )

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

    print(f"Generate {SPECTRUM_TYPE} spectra for {s.output_name}")

    metrics = get_power_metrics()
    spectra_by_model = calculate_power_metrics(
        s,
        datasets,
        metrics=metrics,
        leadtime_dim=leadtime_dim,
        period_dim=period_dim,
    )

    return plot_power_metrics(
        s,
        datasets,
        spectra_by_model,
        metrics=metrics,
        leadtime_dim=leadtime_dim,
        period_dim=period_dim,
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
            if "mlfc" in PLOT_MODELS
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
