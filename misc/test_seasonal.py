from pathlib import Path

import xarray as xr

import warnings
from dask.array import PerformanceWarning
warnings.simplefilter("ignore", FutureWarning)
warnings.filterwarnings(
    "ignore",
    category=PerformanceWarning,
)

from dask.diagnostics.progress import ProgressBar

import earthml
from earthml import Settings
from earthml.metrics import (
    is_deterministic,
    is_probabilistic,
    get_metrics,
    get_experiment_configs,
    get_and_subset_datasets,
    calculate_save_and_subset_climatologies,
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


def main() -> None:
    plot_mode: PlotMode = "maps"

    plot_mlfc = True

    force_clim_recalc = True
    interpolate = False

    metrics = [
        # ==========================================================
        # Deterministic Metrics (Absolute Fields)
        # ==========================================================
        "bias",
        # "mae",
        # "mse",
        "rmse",
        # "nrmse",
        # "corr",
        # "r2",
        # "fc_std",
        # "an_std",
        # "std_ratio",

        # ==========================================================
        # Deterministic Metrics (Anomaly Fields)
        # ==========================================================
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

        # ==========================================================
        # Skill Scores vs Climatology
        # ==========================================================
        # "mse_skill_clim",
        # "mae_anom_skill_clim",
        # "mse_anom_skill_clim",
        # "rmse_anom_skill_clim",
        # "ens_member_mse_anom_skill_clim",
        # "mean_member_mse_anom_skill_clim",

        # ==========================================================
        # Ensemble / Probabilistic Metrics (Absolute Fields)
        # ==========================================================
        # "ens_member_rmse",
        # "mean_member_rmse",
        # "spread",
        # "spread_skill_ratio",
        # "crps",
        # "rank_histogram",

        # ==========================================================
        # Ensemble / Probabilistic Metrics (Anomaly Fields)
        # ==========================================================
        # "ens_member_rmse_anom",
        # "mean_member_rmse_anom",
        # "spread_anom",
        # "spread_anom_skill_ratio",
        # "crps_anom",
        # "rank_histogram_anom",

        # ==========================================================
        # ROC AUC (Anomaly Terciles)
        # ==========================================================
        # "roc_anom_lower",
        # "roc_anom_middle",
        # "roc_anom_upper",
    ]

    variables = [
        # "t2m",
        "mslp",
        # "d2m",
        # "u10",
        # "v10",
        # "sst",
        # "tprate",
    ]
    regions = {
        # "ConUS": {
        #     "lon": (-130, -60),
        #     "lat": (50, 25),
        # },
        # "Europe": {
        #     "lon": (-30, 60),
        #     "lat": (80, 30),
        # },
        # "Pacific": {
        #     "lon": (-200, -120),
        #     "lat": (30, -30),
        # },
        "World": None,
    }

    # ConUS
    # lat_range = (50, 25)
    # lon_range = (-130, -60)
    # Europe
    # lat_range = (80, 30)
    # lon_range = (-30, 60)
    # World
    lat_range = None
    lon_range = None

    region_name = "World"
    region_location = {
        "lon": None,
        "lat": None,
    }

    avail_start_period = "05"
    wanted_start_periods = [avail_start_period,]
    period = "months"
    clim_period = "month"

    time_range = None
    # time_range = ("2018-01-01", "2022-12-31")
    leadtime_agg_coord = "leadtime_seasonal"

    # var_fc = "tas"
    # var_an = "var167"
    # var_file = "t2m"
    var_fc = "psl"
    var_an = "var151"
    var_file = "mslp"

    print(f"Generate {plot_mode} for {var_file} (var_fc={var_fc}, var_an={var_an}) in {regions} (lon={lon_range}, lat={lat_range})")

    s = Settings(
        root_dir=Path("/work/cmcc/jd19424/ML/MLBC/seasonal"),
        lead_period_offset=0,
        var_file=var_file,
        var_fc=var_fc,
        var_an=var_an,
        model_fc=f"sps4_ensmean_anom_{avail_start_period}",
        model_an=f"era5_anom_{avail_start_period}",
        leadtime_unit="month",
        leadtimes=[1, 2, 3, 4, 5, 6],
        region_name=region_name,
        region=region_location,
        train_start="1993-05-01",
        train_end="2020-12-01",
        test_start="2021-01-01",
        test_end="2022-05-01",
        target_mode="analysis",
        seed=42,
        realization_as_channel=False,
        output_realizations="deterministic",
        split_strategy="time",
        net_name="SmaAt_UNet",
        loss_name="MSELoss",
        init_learning_rate=3e-4,
        weight_decay=1e-4,
        batch_size=8,
        max_epochs=50,
        target_realization_avg=False,
        fill_nan_value=0.0,
        torch_mask="target",
        training_norm="GroupNorm",
        reduction_ratio=16,
        kernels_per_layer=1,
        base_channels=32,
        train_fraction=0.85,
        accumulate_grad_batches=4,
        early_stopping_patience=10,
        torch_workers=4,
        trainer_precision="bf16-mixed",
    )
    s.make_dirs()
    s.save_config()

    print(s)

    n = 0
    valid_time_range = (s.train_start, s.test_end) if time_range is None else time_range
    fc, an, mlfc = get_and_subset_datasets(
        s,
        period=period,
        lat_range=lat_range,
        lon_range=lon_range,
        time_range=valid_time_range,
        interpolate=interpolate,
        engine="netcdf",
        build_analysis=False,
        coord_rename_fc=[["time", "leadtime"], ["year", "time"]],
        coord_rename_an=[["time", "leadtime"], ["year", "time"]],
    )

    print(fc)

    fc_clim, an_clim, mlfc_clim = calculate_save_and_subset_climatologies(
        s,
        period=period,
        force=force_clim_recalc,
        clim_period=clim_period,
        lat_range=lat_range,
        lon_range=lon_range,
        time_range=(s.train_start, s.test_end),
        interpolate=interpolate,
        engine="netcdf",
        build_analysis=False,
        coord_rename_fc=[["time", "leadtime"], ["year", "time"]],
        coord_rename_an=[["time", "leadtime"], ["year", "time"]],
    )

    print(fc_clim)

    if plot_mode in {"maps", "all"}:
        deterministic_metrics = [m for m in metrics if is_deterministic(m)]
        probabilistic_metrics = [m for m in metrics if is_probabilistic(m)]

        metric_maps_det = xr.Dataset()
        metric_maps_prob = xr.Dataset()
        if len(deterministic_metrics) != 0:
            print("Get deterministic metric maps")
            metric_maps_det = get_metrics(
                an=an,
                fc=mlfc if plot_mlfc and mlfc is not None else fc,
                var=s.var_file,
                metric_kind="maps",
                leadtime_agg=True,
                realization_agg=True,
                an_clim=an_clim,
                fc_clim=mlfc_clim if plot_mlfc and mlfc_clim is not None else fc_clim,
                metrics=deterministic_metrics,
                leadtime_windows=s.seasonal_leadtime_windows,
                leadtime_agg_coord=leadtime_agg_coord,
                clim_period=clim_period,
                period_dim=f"start_{period}",
                periods_requested=wanted_start_periods,
                align=False,
            )
        if len(probabilistic_metrics) != 0:
            print("Get probabilistic metric maps")
            metric_maps_prob = get_metrics(
                an=an,
                fc=mlfc if plot_mlfc and mlfc is not None else fc,
                var=s.var_file,
                metric_kind="maps",
                leadtime_agg=True,
                realization_agg=False,
                an_clim=an_clim,
                fc_clim=mlfc_clim if plot_mlfc and mlfc_clim is not None else fc_clim,
                metrics=probabilistic_metrics,
                leadtime_windows=s.seasonal_leadtime_windows,
                leadtime_agg_coord=leadtime_agg_coord,
                clim_period=clim_period,
                period_dim=f"start_{period}",
                periods_requested=wanted_start_periods,
                align=False,
            )

        metric_maps = xr.merge([metric_maps_det, metric_maps_prob])

        available_metrics = [
            str(x) for x in metric_maps.data_vars
            if str(x) in metrics and str(x) != "rank_histogram"
        ]

        start_periods = [
            str(x) for x in metric_maps[f"start_{period}"].values
            if str(x) in wanted_start_periods
        ]

        print(f"Plotting metrics {available_metrics} for periods {start_periods} for exp {s.output_name}")

        for m in available_metrics:

            dataarrays_to_plot = {"mlfc": metric_maps[m]} if plot_mlfc and mlfc is not None else {"fc": metric_maps[m]}

            # if m in METRIC_IMPROVEMENT:
            #     datasets_to_plot["mlfc_vs_fc"] = xr.Dataset(
            #         {m: METRIC_IMPROVEMENT[m](fc_ds[m], mlfc_ds[m])}
            #     )

            for model, da in dataarrays_to_plot.items():
                for start_period in start_periods:
                    for lead_value in da[leadtime_agg_coord].values:
                        label = safe_label(lead_label(da, lead_value, leadtime_agg_coord))

                        out_file = (
                            s.plot_dir / "maps"
                            / safe_label(start_period)
                            / f"time_{safe_label(valid_time_range)}_lat_{safe_label(lat_range)}_lon_{safe_label(lon_range)}"
                            / m
                            / f"{s.var_fc}_{m}_{model}_lead_{label}.png"
                        )

                        print(f"Saving map {out_file}")

                        plot_map(
                            da,
                            var=s.var_file,
                            metric=m,
                            model=model,
                            start_period=start_period,
                            lead_value=lead_value,
                            out_file=out_file,
                            time_range=valid_time_range,
                            leadtime_dim=leadtime_agg_coord,
                            period_dim=f"start_{period}",
                            var_plot_config=VARIABLE_PLOT_CONFIG,
                            impro_plot_config=IMPROVEMENT_PLOT_CONFIG,
                            force_scale=100,
                        )
                        n += 1



if __name__ == "__main__":
    main()
