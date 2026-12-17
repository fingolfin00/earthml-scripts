#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics.progress import ProgressBar


# =============================================================================
# Configuration
# =============================================================================

VARIABLE = "tcc"

ANALYSIS_STORE = Path(
    f"/work/cmcc/jd19424/ML/MLBC/data/weather_atmo/input/analysis_{VARIABLE}.zarr"
)

FORECAST_STORE = Path(
    f"/work/cmcc/jd19424/ML/MLBC/data/weather_atmo/input/forecast_{VARIABLE}.zarr"
)

TIME_DIM = "time"
LEADTIME_DIM = "leadtime"

LAT_DIM = "latitude"
LON_DIM = "longitude"

# This looks like the most appropriate coordinate from your store.
VALID_TIME_COORD = "actual_forecast_time"

OUTPUT_DIR = Path("zarr_validity")

# Safe global VARIABLE range
#
# Deliberately generous: we are looking for corruption, not meteorological
# extremes.

# mslp [Pa]
# PHYSICAL_MIN = 80_000.0
# PHYSICAL_MAX = 115_000.0

# t2m, d2m [K]
# PHYSICAL_MIN = 170.0
# PHYSICAL_MAX = 350.0

# u10, v10 [m s-1]
# Individual wind components, not wind speed.
# Allow very strong tropical-cyclone values plus margin.
PHYSICAL_MIN = -100.0
PHYSICAL_MAX = 100.0

# tcc
# If stored as fraction [0, 1]:
# PHYSICAL_MIN = 0.0
# PHYSICAL_MAX = 1.0

# Fraction of NaN/Inf cells allowed in a map.
MAX_NONFINITE_FRACTION = 0.0

# A spatial field with a standard deviation smaller than this is suspicious.
MIN_SPATIAL_STD = 1e-6

# Robust anomaly threshold based on median absolute deviation.
ROBUST_Z_THRESHOLD = 8.0

# Separate threshold for forecast-analysis differences.
DIFF_ROBUST_Z_THRESHOLD = 8.0

# Temporal jump threshold.
TEMPORAL_ROBUST_Z_THRESHOLD = 8.0


# =============================================================================
# Utilities
# =============================================================================


def robust_zscore(values: np.ndarray) -> np.ndarray:
    """
    Robust z-score based on median absolute deviation.

    Unlike the regular z-score, a few extremely corrupted samples do not
    strongly move the reference mean/std.
    """

    values = np.asarray(values, dtype=np.float64)

    result = np.full(values.shape, np.nan, dtype=np.float64)

    finite = np.isfinite(values)

    if not finite.any():
        return result

    x = values[finite]

    median = np.median(x)
    mad = np.median(np.abs(x - median))

    if mad == 0 or not np.isfinite(mad):
        result[finite] = 0.0
        return result

    result[finite] = 0.67448975 * (x - median) / mad

    return result


def add_robust_z(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:

    for column in columns:
        df[f"{column}_rz"] = robust_zscore(
            df[column].to_numpy()
        )

    return df


def add_statistical_flag(
    df: pd.DataFrame,
    columns: list[str],
    threshold: float,
    flag_name: str,
) -> pd.DataFrame:

    rz_columns = [
        f"{column}_rz"
        for column in columns
    ]

    df[flag_name] = (
        df[rz_columns]
        .abs()
        .gt(threshold)
        .any(axis=1)
    )

    return df


# =============================================================================
# Metadata checks
# =============================================================================


def check_time_coordinate(
    ds: xr.Dataset,
    name: str,
) -> None:

    times = pd.DatetimeIndex(ds[TIME_DIM].values)

    print()
    print(f"{name} time coordinate")
    print("-" * 80)

    print(f"Samples: {len(times)}")
    print(f"Start:   {times.min()}")
    print(f"End:     {times.max()}")

    duplicates = times.duplicated()

    print(f"Duplicate timestamps: {duplicates.sum()}")
    print(f"Monotonic increasing: {times.is_monotonic_increasing}")

    if duplicates.any():
        print()
        print("Duplicated times:")

        for value in times[duplicates]:
            print(f"  {value}")


# =============================================================================
# Basic field statistics
# =============================================================================


def field_statistics_analysis(
    da: xr.DataArray,
) -> xr.Dataset:

    dims = [LAT_DIM, LON_DIM]

    finite = np.isfinite(da)

    n_cells = da.sizes[LAT_DIM] * da.sizes[LON_DIM]

    finite_count = finite.sum(dim=dims)

    nonfinite_fraction = 1.0 - finite_count / n_cells

    return xr.Dataset(
        {
            "mean": da.mean(dim=dims, skipna=True),
            "std": da.std(dim=dims, skipna=True),
            "min": da.min(dim=dims, skipna=True),
            "max": da.max(dim=dims, skipna=True),
            "nonfinite_fraction": nonfinite_fraction,
        }
    )


def field_statistics_forecast(
    da: xr.DataArray,
) -> xr.Dataset:

    dims = [LAT_DIM, LON_DIM]

    finite = np.isfinite(da)

    n_cells = da.sizes[LAT_DIM] * da.sizes[LON_DIM]

    finite_count = finite.sum(dim=dims)

    nonfinite_fraction = 1.0 - finite_count / n_cells

    return xr.Dataset(
        {
            "mean": da.mean(dim=dims, skipna=True),
            "std": da.std(dim=dims, skipna=True),
            "min": da.min(dim=dims, skipna=True),
            "max": da.max(dim=dims, skipna=True),
            "nonfinite_fraction": nonfinite_fraction,
        }
    )


# =============================================================================
# Temporal discontinuity
# =============================================================================


def temporal_rmse_analysis(
    da: xr.DataArray,
) -> xr.DataArray:

    diff = da.diff(TIME_DIM)

    return np.sqrt(
        (diff**2).mean(
            dim=[LAT_DIM, LON_DIM],
            skipna=True,
        )
    )


def temporal_rmse_forecast(
    da: xr.DataArray,
) -> xr.DataArray:
    """
    Compare successive initialization times independently for each leadtime.
    """

    diff = da.diff(TIME_DIM)

    return np.sqrt(
        (diff**2).mean(
            dim=[LAT_DIM, LON_DIM],
            skipna=True,
        )
    )


# =============================================================================
# Analysis report
# =============================================================================


def build_analysis_report(
    analysis: xr.DataArray,
) -> pd.DataFrame:

    print()
    print("=" * 80)
    print("ANALYSIS CHECK")
    print("=" * 80)

    stats = field_statistics_analysis(analysis)

    temporal_rmse = temporal_rmse_analysis(analysis)

    stats["temporal_rmse"] = temporal_rmse

    print("Reading analysis data and computing statistics...")

    with ProgressBar():
        stats = stats.compute()

    df = stats.to_dataframe().reset_index()

    statistic_columns = [
        "mean",
        "std",
        "min",
        "max",
        "temporal_rmse",
    ]

    df = add_robust_z(
        df,
        statistic_columns,
    )

    # ---------------------------------------------------------------------
    # Hard checks
    # ---------------------------------------------------------------------

    df["flag_nonfinite"] = (
        df["nonfinite_fraction"]
        > MAX_NONFINITE_FRACTION
    )

    df["flag_constant"] = (
        df["std"]
        < MIN_SPATIAL_STD
    )

    df["flag_physical_range"] = (
        (df["min"] < PHYSICAL_MIN)
        | (df["max"] > PHYSICAL_MAX)
    )

    # ---------------------------------------------------------------------
    # Statistical checks
    # ---------------------------------------------------------------------

    df = add_statistical_flag(
        df=df,
        columns=[
            "mean",
            "std",
            "min",
            "max",
        ],
        threshold=ROBUST_Z_THRESHOLD,
        flag_name="flag_statistical_outlier",
    )

    df["flag_temporal_jump"] = (
        df["temporal_rmse_rz"].abs()
        > TEMPORAL_ROBUST_Z_THRESHOLD
    )

    flag_columns = [
        column
        for column in df.columns
        if column.startswith("flag_")
    ]

    df["n_flags"] = df[flag_columns].sum(axis=1)

    df["suspicious"] = df[flag_columns].any(axis=1)

    return df


# =============================================================================
# Forecast report
# =============================================================================


def build_forecast_report(
    forecast: xr.DataArray,
) -> pd.DataFrame:

    print()
    print("=" * 80)
    print("FORECAST CHECK")
    print("=" * 80)

    stats = field_statistics_forecast(forecast)

    stats["temporal_rmse"] = temporal_rmse_forecast(
        forecast
    )

    print("Reading forecast data and computing statistics...")

    with ProgressBar():
        stats = stats.compute()

    df = stats.to_dataframe().reset_index()

    # IMPORTANT:
    #
    # Statistical distributions differ with forecast lead time.
    # Therefore calculate robust z-scores separately for each leadtime.

    outputs = []

    for leadtime, group in df.groupby(
        LEADTIME_DIM,
        sort=True,
    ):

        group = group.copy()

        statistic_columns = [
            "mean",
            "std",
            "min",
            "max",
            "temporal_rmse",
        ]

        group = add_robust_z(
            group,
            statistic_columns,
        )

        group["flag_nonfinite"] = (
            group["nonfinite_fraction"]
            > MAX_NONFINITE_FRACTION
        )

        group["flag_constant"] = (
            group["std"]
            < MIN_SPATIAL_STD
        )

        group["flag_physical_range"] = (
            (group["min"] < PHYSICAL_MIN)
            | (group["max"] > PHYSICAL_MAX)
        )

        group = add_statistical_flag(
            df=group,
            columns=[
                "mean",
                "std",
                "min",
                "max",
            ],
            threshold=ROBUST_Z_THRESHOLD,
            flag_name="flag_statistical_outlier",
        )

        group["flag_temporal_jump"] = (
            group["temporal_rmse_rz"].abs()
            > TEMPORAL_ROBUST_Z_THRESHOLD
        )

        outputs.append(group)

    df = pd.concat(
        outputs,
        ignore_index=True,
    )

    flag_columns = [
        column
        for column in df.columns
        if column.startswith("flag_")
    ]

    df["n_flags"] = df[flag_columns].sum(axis=1)

    df["suspicious"] = df[flag_columns].any(axis=1)

    return df.sort_values(
        [TIME_DIM, LEADTIME_DIM]
    )


# =============================================================================
# Forecast / analysis comparison
# =============================================================================


def build_forecast_analysis_report(
    forecast_ds: xr.Dataset,
    analysis_ds: xr.Dataset,
) -> pd.DataFrame:
    """
    Match each forecast to the analysis valid at actual_forecast_time.

    Produces one row for every:

        initialization time x leadtime

    where a corresponding analysis exists.
    """

    print()
    print("=" * 80)
    print("FORECAST / ANALYSIS CONSISTENCY CHECK")
    print("=" * 80)

    forecast = forecast_ds[VARIABLE]
    analysis = analysis_ds[VARIABLE]

    analysis_times = pd.DatetimeIndex(
        analysis_ds[TIME_DIM].values
    )

    reports = []

    for leadtime in forecast_ds[LEADTIME_DIM].values:

        print()
        print(f"Leadtime {leadtime} h")

        fc = forecast.sel(
            {
                LEADTIME_DIM: leadtime
            }
        )

        valid_times = (
            forecast_ds[VALID_TIME_COORD]
            .sel({LEADTIME_DIM: leadtime})
            .compute()
            .values
        )

        valid_times = pd.DatetimeIndex(
            valid_times
        )

        # Find the corresponding analysis indices.
        analysis_indices = analysis_times.get_indexer(
            valid_times
        )

        matched = analysis_indices >= 0

        n_matched = int(matched.sum())

        print(
            f"Matched {n_matched} / {len(valid_times)} "
            "forecasts to analysis"
        )

        if n_matched == 0:
            continue

        forecast_indices = np.flatnonzero(
            matched
        )

        fc = fc.isel(
            {
                TIME_DIM: forecast_indices
            }
        )

        an = analysis.isel(
            {
                TIME_DIM: analysis_indices[matched]
            }
        )

        # Give the analysis the forecast initialization-time coordinate
        # so xarray performs element-by-element operations rather than
        # trying to align the original time coordinates.
        an = an.assign_coords(
            {
                TIME_DIM: fc[TIME_DIM].values
            }
        )

        diff = fc - an

        dims = [LAT_DIM, LON_DIM]

        metrics = xr.Dataset(
            {
                "bias": diff.mean(
                    dim=dims,
                    skipna=True,
                ),
                "mae": np.abs(diff).mean(
                    dim=dims,
                    skipna=True,
                ),
                "rmse": np.sqrt(
                    (diff**2).mean(
                        dim=dims,
                        skipna=True,
                    )
                ),
                "error_std": diff.std(
                    dim=dims,
                    skipna=True,
                ),
                "error_min": diff.min(
                    dim=dims,
                    skipna=True,
                ),
                "error_max": diff.max(
                    dim=dims,
                    skipna=True,
                ),
            }
        )

        print("Computing differences...")

        with ProgressBar():
            metrics = metrics.compute()

        frame = (
            metrics
            .to_dataframe()
            .reset_index()
        )

        frame[LEADTIME_DIM] = leadtime

        frame["valid_time"] = valid_times[
            matched
        ].values

        reports.append(frame)

    if not reports:
        raise RuntimeError(
            "No forecast samples could be matched to analysis."
        )

    df = pd.concat(
        reports,
        ignore_index=True,
    )

    # Again, treat each forecast lead time independently.
    outputs = []

    for leadtime, group in df.groupby(
        LEADTIME_DIM,
        sort=True,
    ):

        group = group.copy()

        metric_columns = [
            "bias",
            "mae",
            "rmse",
            "error_std",
            "error_min",
            "error_max",
        ]

        group = add_robust_z(
            group,
            metric_columns,
        )

        group = add_statistical_flag(
            df=group,
            columns=metric_columns,
            threshold=DIFF_ROBUST_Z_THRESHOLD,
            flag_name="flag_fc_analysis_outlier",
        )

        outputs.append(group)

    df = pd.concat(
        outputs,
        ignore_index=True,
    )

    df["suspicious"] = df[
        "flag_fc_analysis_outlier"
    ]

    return df.sort_values(
        [TIME_DIM, LEADTIME_DIM]
    )


# =============================================================================
# Summary
# =============================================================================


def print_summary(
    name: str,
    df: pd.DataFrame,
) -> None:

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print(f"Rows checked:      {len(df)}")

    if "suspicious" not in df:
        return

    suspicious = df[
        df["suspicious"]
    ]

    print(
        f"Suspicious rows:   {len(suspicious)} "
        f"({len(suspicious) / len(df) * 100:.3f}%)"
    )

    if suspicious.empty:
        return

    print()
    print("Suspicious samples:")

    display_columns = [
        column
        for column in [
            TIME_DIM,
            LEADTIME_DIM,
            "valid_time",
            "n_flags",
            "mean",
            "std",
            "min",
            "max",
            "nonfinite_fraction",
            "temporal_rmse",
            "bias",
            "mae",
            "rmse",
            "error_std",
        ]
        if column in suspicious.columns
    ]

    print(
        suspicious[
            display_columns
        ].to_string(
            index=False
        )
    )


# =============================================================================
# Main
# =============================================================================


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Opening analysis store...")

    analysis_ds = xr.open_zarr(
        ANALYSIS_STORE,
        consolidated=False,
        chunks="auto",
    )

    print("Opening forecast store...")

    forecast_ds = xr.open_zarr(
        FORECAST_STORE,
        consolidated=False,
        chunks="auto",
    )

    print()
    print("Analysis:")
    print(analysis_ds)

    print()
    print("Forecast:")
    print(forecast_ds)

    # ---------------------------------------------------------------------
    # Basic structure
    # ---------------------------------------------------------------------

    if VARIABLE not in analysis_ds:
        raise KeyError(
            f"{VARIABLE!r} not found in analysis store"
        )

    if VARIABLE not in forecast_ds:
        raise KeyError(
            f"{VARIABLE!r} not found in forecast store"
        )

    if VALID_TIME_COORD not in forecast_ds:
        raise KeyError(
            f"{VALID_TIME_COORD!r} not found in forecast store"
        )

    check_time_coordinate(
        analysis_ds,
        "Analysis",
    )

    check_time_coordinate(
        forecast_ds,
        "Forecast",
    )

    # ---------------------------------------------------------------------
    # Analysis
    # ---------------------------------------------------------------------

    analysis_report = build_analysis_report(
        analysis_ds[VARIABLE]
    )

    analysis_file = (
        OUTPUT_DIR
        / f"{VARIABLE}_analysis_validity.csv"
    )

    analysis_report.to_csv(
        analysis_file,
        index=False,
    )

    # ---------------------------------------------------------------------
    # Forecast
    # ---------------------------------------------------------------------

    forecast_report = build_forecast_report(
        forecast_ds[VARIABLE]
    )

    forecast_file = (
        OUTPUT_DIR
        / f"{VARIABLE}_forecast_validity.csv"
    )

    forecast_report.to_csv(
        forecast_file,
        index=False,
    )

    # ---------------------------------------------------------------------
    # Forecast vs analysis
    # ---------------------------------------------------------------------

    comparison_report = (
        build_forecast_analysis_report(
            forecast_ds,
            analysis_ds,
        )
    )

    comparison_file = (
        OUTPUT_DIR
        / f"{VARIABLE}_forecast_analysis_validity.csv"
    )

    comparison_report.to_csv(
        comparison_file,
        index=False,
    )

    # ---------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------

    print_summary(
        "ANALYSIS SUMMARY",
        analysis_report,
    )

    print_summary(
        "FORECAST SUMMARY",
        forecast_report,
    )

    print_summary(
        "FORECAST / ANALYSIS SUMMARY",
        comparison_report,
    )

    print()
    print("=" * 80)
    print("Reports written to")
    print("=" * 80)

    print(analysis_file)
    print(forecast_file)
    print(comparison_file)


if __name__ == "__main__":
    main()
