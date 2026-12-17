from dataclasses import dataclass
from pathlib import Path

from rich import print

import pandas as pd
import numpy as np
import xarray as xr

import earthml
from earthml import Settings
from earthml.metrics import (
    is_deterministic,
    is_probabilistic,
    get_metrics,
)
from earthml import (
    get_experiment_configs,
    get_and_subset_datasets,
    calculate_save_and_subset_climatologies,
    open_nc,
    ensure_time_coord,
    aggregate_leadtime_ds,
    aggregate_leadtime_da_dayweighted,
)
from earthml.plots import (
    safe_label,
    lead_label,
    PlotMode,
    plot_map,
    plot_profile,
    plot_rank_histogram,
    plot_timeseries
)

# =============================================================================
# Colormaps and plotting configuration
# =============================================================================

VARIABLE_PLOT_CONFIG = {
    "mslp": {
        "bias": {
            "vmin": -12,
            "vmax": 12,
            "ticks": [-12, -10, -8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8, 10, 12],
        },
        "mae": {
            "vmin": 0,
            "vmax": 10,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10],
        },
        "rmse": {
            "vmin": 0,
            "vmax": 10,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        },
        "rmse_anom": {
            "vmin": 0,
            "vmax": 9,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        },
        "ens_member_rmse": {
            "vmin": 0,
            "vmax": 9,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        },
        "ens_member_rmse_anom": {
            "vmin": 0,
            "vmax": 9,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        },
        "mean_member_rmse_anom": {
            "vmin": 0,
            "vmax": 9,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        },
    },

    "t2m": {
        "bias": {
            "vmin": -6,
            "vmax": 6,
            "ticks": [-6, -4, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 4, 6],
        },
        "mae": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 1.5, 2, 4, 6],
        },
        "rmse": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6],
        },
        "rmse_anom": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6],
        },
        "crps": {
            "vmin": 0,
            "vmax": 8,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8],
        },
    },

    "u10": {
        "bias": {
            "vmin": -3,
            "vmax": 3,
            "ticks": [-3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3],
        },
        "mae": {
            "vmin": 0,
            "vmax": 5,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5],
        },
        "rmse": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6],
        },
        "rmse_anom": {
            "vmin": 0,
            "vmax": 3,
            "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3],
        },
    },

    "v10": {
        "bias": {
            "vmin": -3,
            "vmax": 3,
            "ticks": [-4, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3],
        },
        "mae": {
            "vmin": 0,
            "vmax": 5,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5],
        },
        "rmse": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6],
        },
        "rmse_anom": {
            "vmin": 0,
            "vmax": 3,
            "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3],
        },
    },

    "sst": {
        "bias": {
            "vmin": -6,
            "vmax": 6,
            "ticks": [-6, -4, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 4, 6],
        },
        "mae": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 1.5, 2, 4, 6],
        },
        "rmse": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6],
        },
        "rmse_anom": {
            "vmin": 0,
            "vmax": 6,
            "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6],
        },
    },
}

IMPROVEMENT_PLOT_CONFIG = {
    "mslp": {
        "bias": {
            "vmin": -400,
            "vmax": 100,
            "ticks": [-400, -300, -200, -100, 0, 25, 50, 75, 100],
        },
        "rmse": {
            "vmin": -200,
            "vmax": 100,
            "ticks": [-200, -150, -100, -50, 0, 25, 50, 75, 100],
        },
        "rmse_anom": {
            "vmin": -100,
            "vmax": 100,
            "ticks": [-100, -75, -50, -25, 0, 25, 50, 75, 100],
        },
    },
    "t2m": {
        "bias": {
            "vmin": -400,
            "vmax": 100,
            "ticks": [-400, -300, -200, -100, 0, 25, 50, 75, 100],
        },
        "rmse": {
            "vmin": -100,
            "vmax": 100,
            "ticks": [-100, -75, -50, -25, 0, 25, 50, 75, 100],
        },
        "rmse_anom": {
            "vmin": -100,
            "vmax": 100,
            "ticks": [-100, -75, -50, -25, 0, 25, 50, 75, 100],
        },
    },
}

@dataclass
class PreparedComparison:
    fc_ref: xr.Dataset
    an_ref: xr.Dataset
    fc_ref_clim: xr.Dataset
    an_ref_clim: xr.Dataset
    fc_comp: xr.Dataset
    an_comp: xr.Dataset
    fc_comp_clim: xr.Dataset
    an_comp_clim: xr.Dataset


def standardize_reference_ds(
    ds: xr.Dataset,
    *,
    var_old: str,
    var_new: str,
    has_year_dim: bool,
) -> xr.Dataset:
    ds = ds.drop_vars(["lon_bnds", "lat_bnds"], errors="ignore")

    rename_map = {}

    if "lat" in ds.dims or "lat" in ds.coords:
        rename_map["lat"] = "latitude"

    if "lon" in ds.dims or "lon" in ds.coords:
        rename_map["lon"] = "longitude"

    if has_year_dim:
        if "time" in ds.dims or "time" in ds.coords:
            rename_map["time"] = "leadtime"
        if "year" in ds.dims or "year" in ds.coords:
            rename_map["year"] = "time"
    else:
        if "time" in ds.dims or "time" in ds.coords:
            rename_map["time"] = "leadtime"

    if var_old in ds.data_vars:
        rename_map[var_old] = var_new

    ds = ds.rename(rename_map)

    return ds


def standardize_compared_ds(ds: xr.Dataset) -> xr.Dataset:
    if "time" in ds.dims and ds.sizes["time"] == 1:
        ds = ds.squeeze("time", drop=True)

    if "latitude" in ds.coords:
        ds = ds.sortby("latitude")

    if "longitude" in ds.coords:
        ds = ds.assign_coords(longitude=(ds.longitude % 360)).sortby("longitude")

    if "leadtime" in ds.coords:
        ds = ds.assign_coords(leadtime=ds.leadtime - 1)

    return ds


def convert_mslp_units(ds: xr.Dataset, *, var: str) -> xr.Dataset:
    if var == "mslp":
        ds = ds.copy()
        ds[var] = ds[var] / 100.0
        ds[var].attrs["units"] = "hPa"
    return ds


def open_and_prepare_comparison(
    root_dir: Path,
    *,
    avail_start_period: str,
    var_file: str,
    var_fc: str,
    var_an: str,
) -> PreparedComparison:
    input_dir = root_dir / "input"
    macoddo_dir = root_dir / "macoddo"

    fc_ref = open_nc(input_dir / f"sps4_ensmean_anom_{avail_start_period}_{var_file}.nc")
    an_ref = open_nc(input_dir / f"era5_anom_{avail_start_period}_{var_file}.nc")
    fc_ref_clim = open_nc(input_dir / f"sps4_ensmean_clim_{avail_start_period}_{var_file}.nc")
    an_ref_clim = open_nc(input_dir / f"era5_clim_{avail_start_period}_{var_file}.nc")

    fc_comp = open_nc(macoddo_dir / f"sps4_{var_file}_{avail_start_period}_ensmean.nc")
    an_comp = open_nc(macoddo_dir / f"era5_{var_file}_{avail_start_period}.nc")
    fc_comp_clim = open_nc(macoddo_dir / f"sps4_clim_{var_file}_{avail_start_period}_ensmean.nc")
    an_comp_clim = open_nc(macoddo_dir / f"era5_clim_{var_file}_{avail_start_period}.nc")

    fc_ref = standardize_reference_ds(fc_ref, var_old=var_fc, var_new=var_file, has_year_dim=True)
    an_ref = standardize_reference_ds(an_ref, var_old=var_an, var_new=var_file, has_year_dim=True)

    fc_ref_clim = standardize_reference_ds(fc_ref_clim, var_old=var_fc, var_new=var_file, has_year_dim=False)
    an_ref_clim = standardize_reference_ds(an_ref_clim, var_old=var_an, var_new=var_file, has_year_dim=False)

    an_ref = convert_mslp_units(an_ref, var=var_file)
    an_ref_clim = convert_mslp_units(an_ref_clim, var=var_file)

    fc_ref = ensure_time_coord(fc_ref, start=f"1993-{avail_start_period}-01", freq="YS")
    an_ref = ensure_time_coord(an_ref, start=f"1993-{avail_start_period}-01", freq="YS")

    fc_comp = standardize_compared_ds(fc_comp).assign_coords(time=fc_ref.time)
    an_comp = standardize_compared_ds(an_comp).assign_coords(time=an_ref.time)
    fc_comp_clim = standardize_compared_ds(fc_comp_clim)
    an_comp_clim = standardize_compared_ds(an_comp_clim)

    fc_comp = convert_mslp_units(fc_comp, var=var_file)
    an_comp = convert_mslp_units(an_comp, var=var_file)
    fc_comp_clim = convert_mslp_units(fc_comp_clim, var=var_file)
    an_comp_clim = convert_mslp_units(an_comp_clim, var=var_file)

    return PreparedComparison(
        fc_ref=fc_ref,
        an_ref=an_ref,
        fc_ref_clim=fc_ref_clim,
        an_ref_clim=an_ref_clim,
        fc_comp=fc_comp,
        an_comp=an_comp,
        fc_comp_clim=fc_comp_clim,
        an_comp_clim=an_comp_clim,
    )


def print_dataset_summary(name: str, ds: xr.Dataset) -> None:
    print(f"\n{name}")
    print("-" * len(name))
    print("sizes :", dict(ds.sizes))
    print("coords:", list(ds.coords))

def print_diff_stats(name: str, diff: xr.DataArray) -> None:
    diff = diff.compute()

    print(f"\n{name}")
    print("-" * len(name))
    print(f"mean     : {float(diff.mean()):.6f}")
    print(f"abs mean : {float(abs(diff).mean()):.6f}")
    print(f"max abs  : {float(abs(diff).max()):.6f}")
    print(f"min/max  : {float(diff.min()):.6f} / {float(diff.max()):.6f}")

    spatial_dims = [d for d in ("time", "latitude", "longitude") if d in diff.dims]
    if spatial_dims:
        print("by leadtime:", abs(diff).mean(spatial_dims).values)

    flat = int(np.argmax(np.asarray(abs(diff).data)))
    idx = np.unravel_index(flat, diff.shape)

    print("\nLargest mismatch")
    for dim, i in zip(diff.dims, idx):
        print(f"  {dim:<10} {i:>3}  ({diff[dim].values[i]})")
    print(f"  value      {float(diff.values[idx]):.6f}")

def print_monthly_comparison(
    ref: xr.DataArray,
    ref_clim: xr.DataArray,
    other: xr.DataArray,
    other_clim: xr.DataArray,
) -> None:
    monthly_ref = ref + ref_clim
    monthly_other = other + other_clim

    diff = monthly_ref - monthly_other

    print_diff_stats("Monthly reconstruction", diff)

    print("\nLeadtime summary")
    for lt in monthly_ref.leadtime.values:
        a = monthly_ref.sel(leadtime=lt)
        b = monthly_other.sel(leadtime=lt)
        print(
            f"  lt={lt:>3}: "
            f"ref={float(a.mean()):8.3f}  "
            f"other={float(b.mean()):8.3f}  "
            f"abs diff={float(abs(a-b).mean()):.4f}"
        )

data_root_dir = Path("/work/cmcc/jd19424/ML/MLBC/data/seasonal")

avail_start_period = "05"

# var_fc = "tas"
# var_an = "var167"
# var_file = "t2m"
var_fc = "psl"
var_an = "var151"
var_file = "mslp"

data = open_and_prepare_comparison(
    data_root_dir,
    avail_start_period=avail_start_period,
    var_file=var_file,
    var_fc=var_fc,
    var_an=var_an,
)

fc = data.fc_ref
an = data.an_ref
fc_clim = data.fc_ref_clim
an_clim = data.an_ref_clim
fc_comp = data.fc_comp
an_comp = data.an_comp
fc_comp_clim = data.fc_comp_clim
an_comp_clim = data.an_comp_clim

# print_dataset_summary("Forecast", fc)
# print_dataset_summary("Forecast climatology", fc_clim)
# print_dataset_summary("Macoddo forecast", fc_comp)

# print_diff_stats(
#     "Forecast anomalies",
#     fc[var_file] - fc_comp[var_file],
# )

# print_diff_stats(
#     "Forecast climatology",
#     fc_clim[var_file] - fc_comp_clim[var_file],
# )

# print_monthly_comparison(
#     fc[var_file],
#     fc_clim[var_file],
#     fc_comp[var_file],
#     fc_comp_clim[var_file],
# )

# print_dataset_summary("Analysis", an)
# print_dataset_summary("Analysis climatology", an_clim)
# print_dataset_summary("Macoddo analysis", an_comp)

# print_diff_stats(
#     "Analysis anomalies",
#     an[var_file] - an_comp[var_file],
# )

# print_diff_stats(
#     "Analysis climatology",
#     an_clim[var_file] - an_comp_clim[var_file],
# )

# print_monthly_comparison(
#     an[var_file],
#     an_clim[var_file],
#     an_comp[var_file],
#     an_comp_clim[var_file],
# )

# Simple RMSE anomaly / ACC plots for reference and Macoddo

plot_dir = Path("/work/cmcc/jd19424/ML/MLBC/plots/seasonal/compare_cmcc_macoddo")
leadtime_agg_coord = "leadtime_seasonal"
wanted_start_periods = [avail_start_period]
lat_range = "global"
lon_range = "global"
period = "months"

agg_win = {
    "0-1-2": [0, 1, 2],
    "1-2-3": [1, 2, 3],
    "2-3-4": [2, 3, 4],
    "3-4-5": [3, 4, 5],
}


def compute_simple_metrics(fc_da: xr.DataArray, an_da: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    fc_agg = aggregate_leadtime_da_dayweighted(fc_da, agg_win, int(avail_start_period), "leadtime", leadtime_agg_coord)
    an_agg = aggregate_leadtime_da_dayweighted(an_da, agg_win, int(avail_start_period), "leadtime", leadtime_agg_coord)

    # print(fc_agg)

    err = fc_agg - an_agg
    sq = err ** 2

    rmse_xr = np.sqrt(sq.mean("time"))
    rmse_xr_skipna_false = np.sqrt(sq.mean("time", skipna=False))
    rmse_xr_float64 = np.sqrt((err.astype("float64") ** 2).mean("time"))
    rmse_xr_float32 = np.sqrt((err.astype("float32") ** 2).mean("time"))

    print("rmse diff 64-32:",
        float(abs(rmse_xr_float64 - rmse_xr_float32).max().compute()))
    print("rmse diff skipna:",
        float(abs(rmse_xr - rmse_xr_skipna_false).max().compute()))

    n = sq.count("time")

    rmse_N = np.sqrt(sq.sum("time") / n)
    rmse_Nm1 = np.sqrt(sq.sum("time") / (n - 1))

    print("N vs N-1 max:", float(abs(rmse_N - rmse_Nm1).max().compute()))

    print(fc_agg.time.values[:5])
    print(an_agg.time.values[:5])
    print(np.array_equal(fc_agg.time.values, an_agg.time.values))

    fc2, an2 = xr.align(fc_agg, an_agg, join="inner")
    print(fc2.sizes["time"], an2.sizes["time"])
    print(np.array_equal(fc2.time.values, an2.time.values))

    rmse_label_aligned = np.sqrt(((fc_agg - an_agg) ** 2).mean("time"))

    rmse_positional = np.sqrt(
        ((fc_agg.data - an_agg.data) ** 2).mean(axis=fc_agg.get_axis_num("time"))
    )

    rmse_noagg = np.sqrt(((fc_da - an_da) ** 2).mean("time"))
    rmse_agg = aggregate_leadtime_da_dayweighted(rmse_noagg, agg_win, int(avail_start_period), "leadtime", leadtime_agg_coord)

    rmse_list: list[xr.DataArray] = []
    for season_label, leads in agg_win.items():
        fc_sel = fc_da.sel({"leadtime": leads})
        an_sel = an_da.sel({"leadtime": leads})

        rmse = np.sqrt(((fc_sel - an_sel) ** 2).mean(dim=("time", "leadtime")))

        rmse = rmse.expand_dims({"leadtime": [1, 2, 3, 4], leadtime_agg_coord: [season_label]})
        rmse_list.append(rmse)

    rmse_season = xr.concat(rmse_list, dim=leadtime_agg_coord)
    print(rmse_season.coords)

    # rmse = np.sqrt(((fc_agg - an_agg) ** 2).mean("time"))
    acc = xr.corr(fc_agg, an_agg, dim="time")

    rmse = rmse_season

    rmse = rmse.expand_dims(start_months=wanted_start_periods)
    acc = acc.expand_dims(start_months=wanted_start_periods)

    return rmse, acc


def plot_metric_maps(
    da: xr.DataArray,
    *,
    metric: str,
    model: str,
    valid_time_range: tuple[str, str],
) -> None:
    for start_period in wanted_start_periods:
        for lead_value in da[leadtime_agg_coord].values:
            label = safe_label(lead_label(da, lead_value, leadtime_agg_coord))

            out_file = (
                plot_dir / "maps"
                / safe_label(start_period)
                / f"time_{safe_label(valid_time_range)}_lat_{safe_label(lat_range)}_lon_{safe_label(lon_range)}"
                / metric
                / model
                / f"{var_file}_{metric}_{model}_lead_{label}.png"
            )

            print(f"Saving map {out_file}")

            plot_map(
                da,
                var=var_file,
                metric=metric,
                model=model,
                start_period=start_period,
                lead_value=lead_value,
                out_file=out_file,
                time_range=valid_time_range,
                leadtime_dim=leadtime_agg_coord,
                period_dim=f"start_{period}",
                var_plot_config=VARIABLE_PLOT_CONFIG,
                impro_plot_config=IMPROVEMENT_PLOT_CONFIG,
                # force_scale=100,
                plot_type="contourf",
            )


valid_time_range = (
    pd.Timestamp(fc.time.values[0]).strftime("%Y-%m-%d"),
    pd.Timestamp(fc.time.values[-1]).strftime("%Y-%m-%d"),
)

print("Plot valid time range:", valid_time_range)

rmse_ref, acc_ref = compute_simple_metrics(fc[var_file], an[var_file])
rmse_comp, acc_comp = compute_simple_metrics(fc_comp[var_file], an_comp[var_file])

rmse_ncl = open_nc("/work/cmcc/jd19424/ML/MLBC/scripts/rmse_seasonal_time.nc")
rmse_ncl = rmse_ncl.assign_coords({
    leadtime_agg_coord: ("leadtime", np.asarray(list(agg_win.keys()), dtype="U")),
}).expand_dims(start_months=wanted_start_periods)
print("RMSE NCL:\n", rmse_ncl)

plot_metric_maps(
    rmse_ref,
    metric="rmse_anom",
    model="cmcc",
    valid_time_range=valid_time_range,
)

# plot_metric_maps(
#     acc_ref,
#     metric="acc",
#     model="cmcc",
#     valid_time_range=valid_time_range,
# )

plot_metric_maps(
    rmse_comp,
    metric="rmse_anom",
    model="macoddo",
    valid_time_range=valid_time_range,
)

# plot_metric_maps(
#     acc_comp,
#     metric="acc",
#     model="macoddo",
#     valid_time_range=valid_time_range,
# )

plot_metric_maps(
    rmse_ncl["rmse"],
    metric="rmse_anom",
    model="ncl",
    valid_time_range=valid_time_range,
)
