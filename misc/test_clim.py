from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import xskillscore as xs
from dask.diagnostics.progress import ProgressBar

import earthml
from earthml import get_and_subset_datasets, get_experiment_configs
from earthml.metrics.utils import aggregate_leadtime_da
from earthml.plots import plot_map


VARIABLE_PLOT_CONFIG = {
    "mslp": {
        "bias": {
            "vmin": -12,
            "vmax": 12,
            "ticks": [-12, -10, -8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8, 10, 12],
        },
        "rmse_anom": {
            "vmin": 0,
            "vmax": 5,
            # "ticks": 11,
            # "ticks": [0, 0.25, 0.5, 1, 2.5, 3, 3.5, 4, 4.5, 5],
            "ticks": [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        },
    },
    "t2m": {
        "bias": {
            "vmin": -6,
            "vmax": 6,
            "ticks": [-6, -4, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 4, 6],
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
}

variables = [
    # "t2m",
    "mslp",
    # "d2m",
    # "u10",
    # "v10",
    # "sst",
    # "tprate",
]
regions = ["World"] # World, ConUS or None to accept all

start_month = 5
lead_season = "0-1-2"
# lead_season = "1-2-3"
# lead_season = "2-3"
lead_month = 3

# experiments_root = Path("./experiments")
# settings = get_experiment_configs(experiments_root, variables, regions)

var_fc = "mslp"
var_an = "mslp"

clim_period = "month"
time_dim = "time"
realization_dim = "realization"

root_dir = Path("/Users/jacopodallaglio/ML/training/data/cdo/")
plot_dir = root_dir / "plots"

fc_cdo = xr.open_dataset(root_dir / f"monthly_{var_fc}/sps4_{var_fc}_{start_month:02}_ensmean.nc")
fc_cdo = fc_cdo.assign_coords(
    # leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    month=("time", [start_month] * fc_cdo.sizes["time"]),
)

an_cdo = xr.open_dataset(root_dir / f"monthly_{var_an}/era5_{var_an}_{start_month:02}.nc")
an_cdo = an_cdo.assign_coords(
    # leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    month=("time", [start_month] * an_cdo.sizes["time"]),
)

valid_time_range = (
    pd.Timestamp(fc_cdo.time.values[0]).strftime("%Y-%m-%d"),
    pd.Timestamp(fc_cdo.time.values[-1]).strftime("%Y-%m-%d"),
)

fc_anom_cdo = xr.open_dataset(root_dir / f"anom_{var_fc}/sps4_{var_fc}_{start_month:02}_ensmean.nc")
fc_anom_cdo = fc_anom_cdo.assign_coords(
    # leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    month=("time", [start_month] * fc_anom_cdo.sizes["time"]),
)

an_anom_cdo = xr.open_dataset(root_dir / f"anom_{var_fc}/era5_{var_fc}_{start_month:02}.nc")
an_anom_cdo = an_anom_cdo.assign_coords(
    # leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    month=("time", [start_month] * an_anom_cdo.sizes["time"]),
)

# lead_windows = {
#     "0-1": [1, 2],
#     "1-2": [2, 3],
#     "2-3": [3, 4],
#     "3-4": [4, 5],
#     "4-5": [5, 6],
# }
lead_windows = {
    "0-1-2": [1, 2, 3],
    "1-2-3": [2, 3, 4],
    "2-3-4": [3, 4, 5],
    "3-4-5": [4, 5, 6],
}

# Aggregate by lead-season
fc_cdo_da = aggregate_leadtime_da(
    da=fc_cdo[var_fc],
    windows=lead_windows,
    leadtime_dim=fc_cdo.earthml.guessed_dims.leadtime,
    leadtime_agg_coord="leadtime_seasonal",
).chunk({time_dim: -1})
an_cdo_da = aggregate_leadtime_da(
    da=an_cdo[var_an],
    windows=lead_windows,
    leadtime_dim=an_cdo.earthml.guessed_dims.leadtime,
    leadtime_agg_coord="leadtime_seasonal",
).chunk({time_dim: -1})

fc_anom_cdo_da = aggregate_leadtime_da(
    da=fc_anom_cdo[var_fc],
    windows=lead_windows,
    leadtime_dim=fc_anom_cdo.earthml.guessed_dims.leadtime,
    leadtime_agg_coord="leadtime_seasonal",
).chunk({time_dim: -1})
an_anom_cdo_da = aggregate_leadtime_da(
    da=an_anom_cdo[var_an],
    windows=lead_windows,
    leadtime_dim=an_anom_cdo.earthml.guessed_dims.leadtime,
    leadtime_agg_coord="leadtime_seasonal",
).chunk({time_dim: -1})

for lead in fc_anom_cdo_da["leadtime_seasonal"].values:
    x = fc_anom_cdo_da.sel(leadtime_seasonal=lead, drop=True)
    print(lead, float(x.mean().compute()) / 100.0)

# sel = {"leadtime": 0, "time": 3, "latitude": slice(20,30), "longitude": slice(20, 30)}
# an_cdo_diff = (
#     an_anom.isel(sel).values
#     - an_anom_cdo[s.var_an].isel(sel).values
# )
# fc_cdo_diff = (
#     fc_anom_ens_mean.isel(sel).values
#     - fc_anom_cdo[s.var_fc].isel(sel).values
# )

# print(f"ERA5 xarray - cdo anomaly diff {sel}\n", an_cdo_diff)
# print(f"SPS4 xarray - cdo anomaly diff {sel}\n", fc_cdo_diff)
# import sys; sys.exit()

rmse_anom_cdo: xr.DataArray = np.sqrt(
    ((fc_anom_cdo_da - an_anom_cdo_da) ** 2)
    .groupby(f"{time_dim}.{clim_period}")
    .mean(time_dim)
)

# ACC
def corr_one_month(fc_g: xr.DataArray) -> xr.DataArray:
    an_g = an_anom_cdo_da.sel({time_dim: fc_g[time_dim]})
    return xr.corr(fc_g, an_g, dim=time_dim)

acc_cdo = fc_anom_cdo_da.groupby(f"{time_dim}.{clim_period}").map(corr_one_month)

bias_cdo = ((fc_cdo_da - an_cdo_da)
    .groupby(f"{time_dim}.{clim_period}")
    .mean(time_dim)
)

# rmse_anom_cdo = aggregate_leadtime_da(
#     da=rmse_anom_cdo,
#     windows=lead_windows,
#     leadtime_dim=rmse_anom_cdo.earthml.guessed_dims.leadtime,
#     leadtime_agg_coord="leadtime_seasonal",
# )

# acc_cdo = aggregate_leadtime_da(
#     da=acc_cdo,
#     windows=lead_windows,
#     leadtime_dim=acc_cdo.earthml.guessed_dims.leadtime,
#     leadtime_agg_coord="leadtime_seasonal",
# )

# bias_cdo = aggregate_leadtime_da(
#     da=bias_cdo,
#     windows=lead_windows,
#     leadtime_dim=bias_cdo.earthml.guessed_dims.leadtime,
#     leadtime_agg_coord="leadtime_seasonal",
# )

# print(rmse_anom_cdo)
metrics = {
    # "bias": bias,
    # "rmse_anom": rmse_anom,
    # "acc": acc,
    # "bias": bias_season,
    # "rmse_anom": rmse_anom_season,
    # "acc": acc_season,
    # "bias": bias_cdo,
    "rmse_anom": rmse_anom_cdo,
    "acc": acc_cdo,
    # "mean_member_rmse_anom": mean_member_rmse_anom,
    # "rmse": rmse,
}

for metric, metric_da in metrics.items():
    # with ProgressBar():
    #     print(metric, metric_da.sel({"leadtime_seasonal": lead_season, "month": start_month}).mean().values)
        # print(metric, metric_da.sel({"leadtime_seasonal": lead_month, "month": start_month}).mean().values)

    # for r in mean_member_rmse_anom[realization_dim].values:
    plot_map(
        da=metric_da,
        var=var_fc,
        metric=metric,
        model="fc",
        start_period=start_month,
        lead_value=lead_season,
        # lead_value=lead_month,
        out_file=plot_dir / f"{var_fc}_{metric}.png",
        time_range=valid_time_range,
        leadtime_dim="leadtime_seasonal",
        period_dim="month",
        var_plot_config=VARIABLE_PLOT_CONFIG,
        impro_plot_config=IMPROVEMENT_PLOT_CONFIG,
    )


# for s in settings:
    # from dataclasses import replace
    # s = replace(s, lead_period_offset=0)

    # Get data
    # valid_time_range = (s.train_start, s.test_end)
    # fc, an, mlfc = get_and_subset_datasets(
    #     s,
    #     period="months",
    #     lat_range=None,
    #     lon_range=None,
    #     time_range=valid_time_range,
    #     interpolate=True,
    # )

    # fc_da = fc[s.var_fc]
    # an_da = an[s.var_an]

    # # Aggregate by lead-season
    # fc_season_da = aggregate_leadtime_da(
    #     da=fc_da,
    #     windows=s.seasonal_leadtime_windows,
    #     leadtime_dim=fc_da.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})
    # an_season_da = aggregate_leadtime_da(
    #     da=an_da,
    #     windows=s.seasonal_leadtime_windows,
    #     leadtime_dim=an_da.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})

    # # Calculate climatologies
    # fc_clim = fc_da.groupby(f"{time_dim}.{clim_period}").mean(time_dim)
    # # fc_clim = (
    # #     fc_da
    # #     .mean(realization_dim)
    # #     .groupby(f"{time_dim_fc}.{clim_period}")
    # #     .mean(time_dim_fc)
    # # )
    # an_clim = an_da.groupby(f"{time_dim}.{clim_period}").mean(time_dim)

    # # Calculate anomalies
    # fc_anom = (fc_da.groupby(f"{time_dim}.{clim_period}") - fc_clim).chunk({time_dim: -1})
    # an_anom = (an_da.groupby(f"{time_dim}.{clim_period}") - an_clim).chunk({time_dim: -1})

    # fc_anom_season = aggregate_leadtime_da(
    #     da=fc_anom,
    #     windows=s.seasonal_leadtime_windows,
    #     leadtime_dim=fc_anom.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # )
    # an_anom_season = aggregate_leadtime_da(
    #     da=an_anom,
    #     windows=s.seasonal_leadtime_windows,
    #     leadtime_dim=an_anom.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # )

    # # Ensemble means
    # fc_anom_ens_mean = fc_anom.mean(realization_dim)
    # fc_ens_mean = fc_da.mean(realization_dim)

    # fc_anom_ens_mean_season = aggregate_leadtime_da(
    #     da=fc_anom_ens_mean,
    #     windows=s.seasonal_leadtime_windows,
    #     leadtime_dim=fc_anom_ens_mean.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})

    # fc_ens_mean_season = aggregate_leadtime_da(
    #     da=fc_ens_mean,
    #     windows=s.seasonal_leadtime_windows,
    #     leadtime_dim=fc_ens_mean.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})

    # fc_anom_ens_mean = fc_anom_ens_mean.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    # )
    # fc_ens_mean = fc_ens_mean.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    # )
    # an_da = an_da.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    # )
    # an_anom = an_anom.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    # )

    # # Bias
    # bias = ((fc_ens_mean - an_da)
    #     .groupby(f"{time_dim}.{clim_period}")
    #     .mean(time_dim)
    # )
    # bias_season = ((fc_ens_mean_season - an_season_da)
    #     .groupby(f"{time_dim}.{clim_period}")
    #     .mean(time_dim)
    # )

    # # Raw field RMSE
    # # rmse: xr.DataArray = np.sqrt(
    # #     ((fc_ens_mean - an_da) ** 2)
    # #     .groupby(f"{time_dim}.{clim_period}")
    # #     .mean(time_dim)
    # # )

    # # Anomaly RMSE
    # rmse_anom: xr.DataArray = np.sqrt(
    #     ((fc_anom_ens_mean - an_anom) ** 2)
    #     .groupby(f"{time_dim}.{clim_period}")
    #     .mean(time_dim)
    # )
    # rmse_anom_season: xr.DataArray = np.sqrt(
    #     ((fc_anom_ens_mean_season - an_anom_season) ** 2)
    #     .groupby(f"{time_dim}.{clim_period}")
    #     .mean(time_dim)
    # )

    # # Anomaly RMSE with xskillscore library
    # # def rmse_for_month(fc_g: xr.DataArray) -> xr.DataArray:
    # #     an_g = an_anom.sel({time_dim: fc_g[time_dim]})
    # #     return xs.rmse(fc_g, an_g, dim=time_dim)

    # # rmse_anom = fc_anom_ens_mean.groupby(f"{time_dim}.{clim_period}").map(rmse_for_month)

    # # ACC
    # def corr_one_month(fc_g: xr.DataArray) -> xr.DataArray:
    #     an_g = an_anom.sel({time_dim: fc_g[time_dim]})
    #     return xr.corr(fc_g, an_g, dim=time_dim)

    # acc = fc_anom_ens_mean.groupby(f"{time_dim}.{clim_period}").map(corr_one_month)

    # def corr_one_season(fc_g: xr.DataArray) -> xr.DataArray:
    #     an_g = an_anom_season.sel({time_dim: fc_g[time_dim]})
    #     return xr.corr(fc_g, an_g, dim=time_dim)

    # acc_season = fc_anom_ens_mean_season.groupby(f"{time_dim}.{clim_period}").map(corr_one_season)

    # Average of per-member anomaly RMSE
    # mean_member_rmse_anom: xr.DataArray = np.sqrt(
    #     ((fc_anom - an_anom) ** 2)
    #     .groupby(f"{time_dim}.{clim_period}")
    #     .mean(time_dim)
    # ).mean(realization_dim)

    # fc_cdo = xr.open_dataset(f"/Users/jacopodallaglio/ML/seasonal/data/cdo/monthly_{s.var_fc}/sps4_{s.var_fc}_{start_month:02}_ensmean_leadseason.nc")
    # fc_cdo = fc_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", list(s.seasonal_leadtime_windows.keys())),
    #     month=("time", [start_month] * fc_cdo.sizes["time"]),
    # )

    # an_cdo = xr.open_dataset(f"/Users/jacopodallaglio/ML/seasonal/data/cdo/monthly_{s.var_an}/era5_{s.var_an}_{start_month:02}_leadseason.nc")
    # an_cdo = an_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", list(s.seasonal_leadtime_windows.keys())),
    #     month=("time", [start_month] * an_cdo.sizes["time"]),
    # )

    # fc_anom_cdo = xr.open_dataset(f"/Users/jacopodallaglio/ML/seasonal/data/cdo/anom_{s.var_fc}/sps4_{s.var_fc}_{start_month:02}_ensmean_leadseason.nc")
    # fc_anom_cdo = fc_anom_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", list(s.seasonal_leadtime_windows.keys())),
    #     month=("time", [start_month] * fc_anom_cdo.sizes["time"]),
    # )

    # an_anom_cdo = xr.open_dataset(f"/Users/jacopodallaglio/ML/seasonal/data/cdo/anom_{s.var_fc}/era5_{s.var_fc}_{start_month:02}_leadseason.nc")
    # an_anom_cdo = an_anom_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", list(s.seasonal_leadtime_windows.keys())),
    #     month=("time", [start_month] * an_anom_cdo.sizes["time"]),
    # )

    # root_dir = Path("/Users/jacopodallaglio/ML/seasonal/training/data/cdo")
    # plot_dir = root_dir / plots

    # fc_cdo = xr.open_dataset(root_dir / f"monthly_{s.var_fc}/sps4_{s.var_fc}_{start_month:02}_ensmean.nc")
    # fc_cdo = fc_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    #     month=("time", [start_month] * fc_cdo.sizes["time"]),
    # )

    # an_cdo = xr.open_dataset(root_dir / f"monthly_{s.var_an}/era5_{s.var_an}_{start_month:02}.nc")
    # an_cdo = an_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    #     month=("time", [start_month] * an_cdo.sizes["time"]),
    # )

    # fc_anom_cdo = xr.open_dataset(root_dir / f"anom_{s.var_fc}/sps4_{s.var_fc}_{start_month:02}_ensmean.nc")
    # fc_anom_cdo = fc_anom_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    #     month=("time", [start_month] * fc_anom_cdo.sizes["time"]),
    # )

    # an_anom_cdo = xr.open_dataset(root_dir / f"anom_{s.var_fc}/era5_{s.var_fc}_{start_month:02}.nc")
    # an_anom_cdo = an_anom_cdo.assign_coords(
    #     leadtime_seasonal=("leadtime", [1,2,3,4,5,6]),
    #     month=("time", [start_month] * an_anom_cdo.sizes["time"]),
    # )

    # # lead_windows = {
    # #     "0-1": [1, 2],
    # #     "1-2": [2, 3],
    # #     "2-3": [3, 4],
    # #     "3-4": [4, 5],
    # #     "4-5": [5, 6],
    # # }
    # lead_windows = s.seasonal_leadtime_windows

    # # Aggregate by lead-season
    # fc_cdo_da = aggregate_leadtime_da(
    #     da=fc_cdo[s.var_fc],
    #     windows=lead_windows,
    #     leadtime_dim=fc_cdo.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})
    # an_cdo_da = aggregate_leadtime_da(
    #     da=an_cdo[s.var_an],
    #     windows=lead_windows,
    #     leadtime_dim=an_cdo.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})

    # fc_anom_cdo_da = aggregate_leadtime_da(
    #     da=fc_anom_cdo[s.var_fc],
    #     windows=lead_windows,
    #     leadtime_dim=fc_anom_cdo.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})
    # an_anom_cdo_da = aggregate_leadtime_da(
    #     da=an_anom_cdo[s.var_an],
    #     windows=lead_windows,
    #     leadtime_dim=an_anom_cdo.earthml.guessed_dims.leadtime,
    #     leadtime_agg_coord="leadtime_seasonal",
    # ).chunk({time_dim: -1})

    # # sel = {"leadtime": 0, "time": 3, "latitude": slice(20,30), "longitude": slice(20, 30)}
    # # an_cdo_diff = (
    # #     an_anom.isel(sel).values
    # #     - an_anom_cdo[s.var_an].isel(sel).values
    # # )
    # # fc_cdo_diff = (
    # #     fc_anom_ens_mean.isel(sel).values
    # #     - fc_anom_cdo[s.var_fc].isel(sel).values
    # # )

    # # print(f"ERA5 xarray - cdo anomaly diff {sel}\n", an_cdo_diff)
    # # print(f"SPS4 xarray - cdo anomaly diff {sel}\n", fc_cdo_diff)
    # # import sys; sys.exit()

    # rmse_anom_cdo: xr.DataArray = np.sqrt(
    #     ((fc_anom_cdo_da - an_anom_cdo_da) ** 2)
    #     .groupby(f"{time_dim}.{clim_period}")
    #     .mean(time_dim)
    # )

    # # ACC
    # def corr_one_month(fc_g: xr.DataArray) -> xr.DataArray:
    #     an_g = an_anom_cdo_da.sel({time_dim: fc_g[time_dim]})
    #     return xr.corr(fc_g, an_g, dim=time_dim)

    # acc_cdo = fc_anom_cdo_da.groupby(f"{time_dim}.{clim_period}").map(corr_one_month)

    # bias_cdo = ((fc_cdo_da - an_cdo_da)
    #     .groupby(f"{time_dim}.{clim_period}")
    #     .mean(time_dim)
    # )

    # # rmse_anom_cdo = aggregate_leadtime_da(
    # #     da=rmse_anom_cdo,
    # #     windows=lead_windows,
    # #     leadtime_dim=rmse_anom_cdo.earthml.guessed_dims.leadtime,
    # #     leadtime_agg_coord="leadtime_seasonal",
    # # )

    # # acc_cdo = aggregate_leadtime_da(
    # #     da=acc_cdo,
    # #     windows=lead_windows,
    # #     leadtime_dim=acc_cdo.earthml.guessed_dims.leadtime,
    # #     leadtime_agg_coord="leadtime_seasonal",
    # # )

    # # bias_cdo = aggregate_leadtime_da(
    # #     da=bias_cdo,
    # #     windows=lead_windows,
    # #     leadtime_dim=bias_cdo.earthml.guessed_dims.leadtime,
    # #     leadtime_agg_coord="leadtime_seasonal",
    # # )

    # print(rmse_anom)
    # metrics = {
    #     # "bias": bias,
    #     # "rmse_anom": rmse_anom,
    #     # "acc": acc,
    #     # "bias": bias_season,
    #     # "rmse_anom": rmse_anom_season,
    #     # "acc": acc_season,
    #     # "bias": bias_cdo,
    #     "rmse_anom": rmse_anom_cdo,
    #     "acc": acc_cdo,
    #     # "mean_member_rmse_anom": mean_member_rmse_anom,
    #     # "rmse": rmse,
    # }

    # for metric, metric_da in metrics.items():
    #     # with ProgressBar():
    #     #     print(metric, metric_da.sel({"leadtime_seasonal": lead_season, "month": start_month}).mean().values)
    #         # print(metric, metric_da.sel({"leadtime_seasonal": lead_month, "month": start_month}).mean().values)

    #     # for r in mean_member_rmse_anom[realization_dim].values:
    #     plot_map(
    #         da=metric_da,
    #         var=s.var_fc,
    #         metric=metric,
    #         model="fc",
    #         start_period=start_month,
    #         # lead_value=lead_season,
    #         lead_value=lead_month,
    #         out_file=plot_dir / f"{s.var_fc}_{metric}.png",
    #         time_range=valid_time_range,
    #         leadtime_dim="leadtime_seasonal",
    #         period_dim="month",
    #         var_plot_config=VARIABLE_PLOT_CONFIG,
    #         impro_plot_config=IMPROVEMENT_PLOT_CONFIG,
    #     )
