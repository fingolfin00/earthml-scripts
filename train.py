from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal, TypedDict

from pathlib import Path
from itertools import product
from copy import deepcopy
from dataclasses import replace

import gc

import logging

import numpy as np
import pandas as pd
import xarray as xr

from dask.diagnostics.progress import ProgressBar

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.utils.data import DataLoader
import lightning as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    RichProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger

from earthml import (
    Region,
    LeadtimeUnit,
    ClimPeriod,
    TargetMode,
    XarrayDataset,
    Normalize,
    MonthlyNormalize,
    SplitDataModule,
    LearningRateChangePrinter,
    RichEarlyStopping,
    Table,
    Settings,
    calculate_climatology,
    select_clim_for_time,
    open_zarr,
    save_zarr,
    safe_chunk_spec,
    configure_logging,
    get_logger,
    add_file_handler,
    remove_file_handler,
    log_renderable,
    build_net,
    diagnostics,
)


class XarrayPair(TypedDict):
    x: xr.Dataset
    y: xr.Dataset


class LeadtimeDatasets(TypedDict):
    train: XarrayDataset | XarrayPair
    val: XarrayDataset | XarrayPair | None
    test: XarrayDataset | XarrayPair
    x_clim: xr.Dataset | None
    y_clim: xr.Dataset | None
    source_initialization_times: dict[str, np.ndarray]

NeuralMember = tuple[int, int]  # seed, repeat

PredictionRecord = tuple[
    int,                  # leadtime
    str | None,           # initialization period
    str,                  # regional name
    NeuralMember | None,  # neural member
    Path,                 # prediction store
]

TestWeights = Literal["best", "last", "current"]

# ==========================================================
# Experiment configuration
# ==========================================================

EXPERIMENT_TYPE: Literal["weather", "seasonal"] = "seasonal"

FORCE_RETRAIN = False
FORCE_TEST = False
DRY_RUN = False

SAVE_NORMALIZED_FIELDS = True

DETERMINISTIC = False

# Seasonal
EXPERIMENT_NAME = "experiments"
# EXPERIMENT_NAME = "experiments_target"
# EXPERIMENT_NAME = "experiments_short"
# EXPERIMENT_NAME = "experiment_new"

# Weather
# EXPERIMENT_NAME = "weather_atmo"
# EXPERIMENT_NAME = "weather_atmo_debug"
# EXPERIMENT_NAME = "weather_atmo_seed"
# EXPERIMENT_NAME = "weather_atmo_normalization"
# EXPERIMENT_NAME = "weather_atmo_variables"
# EXPERIMENT_NAME = "weather_atmo_normalization_ablation"
# EXPERIMENT_NAME = "weather_atmo_one_year_test"
# EXPERIMENT_NAME = "weather_atmo_encoding_short"
# EXPERIMENT_NAME = "weather_atmo_encoding"
# EXPERIMENT_NAME = "weather_atmo_ablation_fixed_val"
# EXPERIMENT_NAME = "weather_atmo_short_zero_vs_replicate_padding"

REGIONS = {
    # "ConUS": {
    #     "lon": (-130, -60),
    #     "lat": (50, 25),
    # },
    # "Europe": { # too large
    #     "lon": (-30, 60),
    #     "lat": (80, 30),
    # },
    # "Europe": {
    #     "lon": (-15, 40),
    #     "lat": (72.5, 30),
    # },
    # "Pacific": {
    #     "lon": (-200, -120),
    #     "lat": (30, -30),
    # },
    "World": None,
}

VARIABLES = [
    # Atmo
    # "mslp",
    "t2m",
    # "d2m",
    # "u10",
    # "v10",
    # "sst",
    # "tprate",
    # "tcc",
    # Ocean
    # "mlotst",
    # "ssh",
    # "sss",
    # "t20d",
]

ABLATION_MODE: Literal[
    "ofat", # one factor at a time
    "grid", # all combinations
] = "ofat"

ABLATIONS = {
    # "train_subsamples": [
    #     264,
    #     500,
    #     1000,
    #     1200,
    #     1250,
    #     1300,
    #     1500,
    #     2000,
    #     None,
    # ],
    # "sample_target_std": [
    #     "target",
    # ],
    # "init_learning_rate": [
    #     1e-4,
    #     3e-4,
    #     1e-3,
    # ],
    # "smaatunet_kwargs.base_channels": [
    #     32,
    #     64,
    #     128,
    # ],
    # "seed": [
    #     41,
    #     42,
    #     43,
    #     44,
    # ],
}

# ==========================================================
# Main
# ==========================================================

def main() -> None:
    # Reproducibility
    if DETERMINISTIC:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)

    for region_name, region_location in REGIONS.items():
        for var in VARIABLES:
            if var in {"mlotst", "ssh", "sss", "t20d"}:
                var_type_fc = "ocean"
                reanalysis_model = "oras5"
            else:
                var_type_fc = "atmo"
                reanalysis_model = "era5"

            accelerator, _ = resolve_accelerator_and_device()

            weather_settings = Settings(
                root_dir=None,
                data_root_dir=Path("/work/cmcc/jd19424/ML/MLBC/data/weather_atmo"),
                exp_root_dir=Path(f"/work/cmcc/jd19424/ML/MLBC/experiments/{EXPERIMENT_NAME}"),
                plot_root_dir=Path(f"/work/cmcc/jd19424/ML/MLBC/plots/{EXPERIMENT_NAME}"),

                extra_suffix_folder="",

                var_file_fc=var,
                var_file_an=var,
                var_fc=var,
                var_an=var,

                model_fc="forecast",
                model_an="analysis",

                lead_period_offset=0,

                leadtime_unit=LeadtimeUnit.HOURS,
                leadtimes=[
                    12,
                    24,
                    36,
                    48,
                    60,
                    72,
                ],
                seasonal_window_size=1,

                # short ECMWF experiment
                # train_start="2023-01-01",
                # train_end="2023-05-12", # 132nd day of the year (264 train samples)
                # val_start="2024-01-01",
                # val_end="2024-02-05", # 36th day of the year (72 val samples)
                # test_start="2025-01-01",
                # # test_end="2025-10-01",
                # test_end="2025-05-12", # same season of short exp train period
                # train_subsamples=None,
                # val_subsamples=None,

                # long ECMWF experiment
                # train_start="2019-10-14", # some data removed
                # train_end="2023-12-31", # ignored if split strategy is time/random
                # val_start="2024-01-01", # ignored if split strategy is time/random
                # val_end="2024-12-31",
                # test_start="2025-01-01",
                # test_end="2025-09-30",
                # # test_end="2025-05-12", # same season of short exp train period
                # train_subsamples=None,
                # val_subsamples=None,

                # one year of test ECMWF experiment
                train_start="2019-10-14", # some data removed
                train_end="2023-10-13", # ignored if split strategy is time/random
                val_start="2023-10-14", # ignored if split strategy is time/random
                val_end="2024-10-13",
                test_start="2024-10-14",
                test_end="2025-09-30",
                # test_end="2025-05-12", # same season of short exp train period
                train_subsamples=None,
                val_subsamples=None,
                # train_subsamples=1300,
                # val_subsamples=500,
                # val_subsamples=72, # ablation

                # separate_training_by_init_period=ClimPeriod.MONTH,
                separate_training_by_init_period=None,

                regional_training=False,
                regional_training_lat_size=60.0,
                regional_training_lon_size=30.0,
                region_name=region_name,
                region=region_location,

                # clim_period=ClimPeriod.MONTH,
                clim_period=ClimPeriod.MONTH_HOUR,

                target_mode="analysis",

                # seed=(41, 42),
                # neural_repeats=2,
                seed=42,
                neural_repeats=1,

                channel_representation="variable",
                # output_realizations="ensemble",
                output_realizations="deterministic",

                split_strategy="explicit",
                shuffle_train_batch=True,

                normalization="full",

                normalization_input_mean="channel",
                normalization_input_std="channel",
                normalization_target_mean="channel",
                # normalization_target_mean=0, # residual
                normalization_target_std="channel",

                sample_target_mean="input", # only for sample modes
                sample_target_std="input", # only for sample modes

                extra_input_variables=(
                  # "mslp",
                  # "u10",
                  # "v10",
                  # "tcc",
                  # "d2m",
                ),

                climatology_encoding=False,
                climatology_error_encoding=False,
                temporal_evolution_encoding=(
                    # -4,
                    # -3,
                    # -2,
                    # -1,
                ),
                seasonal_encoding=False, # automatically set to False if channel_representation="init_period"
                ensemble_encoding=False,
                spatial_encoding=False,
                orography_encoding=False,
                orography_path=Path("/work/cmcc/jd19424/ML/MLBC/data/orography/era5_orography.zarr"),

                input_realization_avg=False, # pass esemble mean for input

                # NN
                net_name="SmaAt_UNet",
                smaatunet_kwargs=dict(
                    reduction_ratio=16,
                    depth=5,
                    kernels_per_layer=2,
                    conv_kernel_size=3,
                    cbam_kernel_size=7,
                    base_channels=64,
                    bilinear=True,
                    use_cbam=True,
                    use_unet_skip_connections=True,
                    # longitude_padding="circular", # global (seasonal)
                    # longitude_padding="zero", # creates artifacts near the border
                    # longitude_padding="replicate", # regional (weather)
                ),

                # smaatunet_kwargs=dict(
                #     reduction_ratio=8,
                #     depth=2,
                #     kernels_per_layer=1,
                #     base_channels=16,
                #     bilinear=True,
                #     use_cbam=False,
                # ),

                # net_name="ConvNeXtTransformerUNet",
                # convnext_kwargs=dict(
                #     encoder_depths=(1, 1, 1),
                #     decoder_depths=(1, 1),
                #     dims=(8, 16, 32),
                #     drop_path_rate=0.0,
                #     layer_scale_init_value=1e-6,
                #     stem_stride=1,

                #     transformer_depth=0, # disable transform block
                #     # transformer_depth=1, # enable depth 1 transform block
                #     transformer_heads=8,
                #     transformer_mlp_ratio=4.0,
                #     transformer_dropout=0.0,

                #     refinement_depth=2,

                #     # zero_init_output=True,
                # ),

                # convnext_kwargs = dict(
                #     encoder_depths=(2, 2, 3, 3),
                #     decoder_depths=(2, 2, 2),
                #     dims=(32, 64, 128, 256),
                #     stem_stride=1,

                #     drop_path_rate=0.1,
                #     layer_scale_init_value=1e-6,

                #     transformer_depth=1,
                #     transformer_heads=8,
                #     transformer_mlp_ratio=4.0,
                #     transformer_dropout=0.0,

                #     refinement_depth=2,

                #     # zero_init_output=True,
                # ),

                # Loss
                # loss_name="MSELoss",
                # loss_kwargs={},

                # loss_name="MaskedMSELoss",
                # loss_kwargs=dict(
                #     eps=1e-8,
                # ),

                # loss_name="GeoMSELoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     eps=1e-8,
                # ),

                loss_name="GeoMaskedMSELoss", # latitudes are injected automatically
                loss_kwargs=dict(
                    eps=1e-8,
                ),

                # loss_name="HuberLoss",
                # loss_kwargs=dict(
                #     delta=2.0,
                # ),

                # loss_name="VarNormMaskMSELoss",
                # loss_kwargs=dict(
                #     eps=1e-8,
                # ),

                # loss_name="GeoMaskedMSEMultiScaleLoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     scales_degrees=(30.0, 60.0, 120.0), # scales_degrees are converted automatically to pool_kernel_sizes
                #     scale_weights=(0.1, 0.4, 0.5),
                #     lambda_multiscale=0.5,
                #     lambda_batch_mean=1.0,
                #     lambda_identity=0.5,
                #     pool_stride=3,
                #     eps=1e-8,
                # ),

                # loss_name="SpatialCVaRMSELoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     spatial_patch_size_degrees=10.0, # spatial_patch_size_degrees is converted automatically to patch_size
                #     cvar_fraction=0.2,
                #     lambda_cvar=0.2,
                #     eps=1e-8,
                # ),

                # loss_name="SpatialDegradationMSELoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     # Geographic size of each spatial patch used to compare
                #     # corrected-model MSE against the zero-residual baseline MSE.
                #     # Automatically converted to a grid-cell patch_size.
                #     spatial_patch_size_degrees=10.0,
                #     # Strength of the spatial degradation penalty relative to the
                #     # global GeoMaskedMSE term. Larger values more strongly discourage
                #     # local regions from becoming worse than the baseline forecast.
                #     lambda_degradation=0.2,
                #     # Fraction of spatial patches used for the degradation penalty.
                #     # 0.2 means the loss focuses on the worst 20% of patches according
                #     # to relative degradation.
                #     degradation_fraction=0.2,
                #     # Stabilizes relative degradation where baseline patch MSE is very
                #     # small. The denominator is floored at 2% of the mean baseline
                #     # patch MSE, avoiding excessively large relative penalties.
                #     relative_floor_fraction=0.02,
                #     # Numerical stability constant used in divisions and clamping.
                #     eps=1e-8,
                # ),

                # init_learning_rate=1e-4,
                init_learning_rate=1e-3,
                # weight_decay=1e-3,
                weight_decay=1e-4,
                # weight_decay=0,
                batch_size=16,
                target_realization_avg=False,
                fill_nan_value=0.0,
                torch_mask="target",
                training_norm="BatchNorm2d", # ignored for convnext (uses only LayerNorm)
                # training_norm="GroupNorm",
                # training_norm="LayerNorm", # unsupported for SmaAt UNet
                train_fraction=0.90,
                accumulate_grad_batches=2,
                max_epochs=100,
                early_stopping_patience=30,

                torch_workers=4,
                trainer_precision="bf16-mixed" if accelerator == "gpu" else "32-true",
            )

            seasonal_settings = Settings(
                root_dir=Path("/Users/jacopodallaglio/ML/training/seasonal"),
                data_root_dir=None,
                exp_root_dir=Path(f"/Users/jacopodallaglio/ML/training/seasonal/{EXPERIMENT_NAME}"),
                plot_root_dir=None,

                extra_suffix_folder="",

                var_file_fc=var,
                var_file_an=var,
                var_fc=var,
                var_an=var,

                model_fc=f"sps4_{var_type_fc}",
                model_an=reanalysis_model,

                lead_period_offset=-1,

                leadtime_unit=LeadtimeUnit.MONTHS,
                leadtimes=[
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                ],

                # SPS4 experiment
                train_start="1993-01-01",
                # train_end="2020-12-01",
                train_end="2014-12-01",
                val_start="2015-01-01",
                val_end="2020-12-01",
                test_start="2021-01-01",
                test_end="2024-12-01",
                train_subsamples=None,
                val_subsamples=None,

                # separate_training_by_init_period=ClimPeriod.MONTH,
                separate_training_by_init_period=None,

                regional_training=False,
                regional_training_lat_size=60.0,
                regional_training_lon_size=30.0,
                region_name=region_name,
                region=region_location,

                clim_period=ClimPeriod.MONTH,

                target_mode="analysis",

                seed=42,

                channel_representation="variable",
                # output_realizations="ensemble",
                output_realizations="deterministic",

                split_strategy="explicit",
                shuffle_train_batch=True,

                normalization="full",

                normalization_input_mean="sample",
                normalization_input_std="sample",
                normalization_target_mean=0,
                normalization_target_std="channel",

                sample_target_mean="input", # only for sample modes
                sample_target_std="input", # only for sample modes

                extra_input_variables=(
                #   "mslp",
                #   # "t2m",
                #   "u10",
                #   "v10",
                #   "tprate",
                #   "d2m",
                #   "sst",
                ),

                temporal_evolution_encoding=(
                    # -2,
                    # -1,
                ),
                seasonal_encoding=False, # automatically set to False if channel_representation="init_period"
                ensemble_encoding=False,
                spatial_encoding=False,
                orography_encoding=False,
                orography_path=Path("/Users/jacopodallaglio/ML/training/seasonal/data/input/era5_orography.zarr"),

                input_realization_avg=False, # pass esemble mean for input

                # NN
                net_name="SmaAt_UNet",
                smaatunet_kwargs=dict(
                    reduction_ratio=16,
                    depth=5,
                    kernels_per_layer=2,
                    conv_kernel_size=5,
                    cbam_kernel_size=7,
                    base_channels=64,
                    bilinear=True,
                    use_cbam=True,
                    use_unet_skip_connections=True,
                    # longitude_padding = "circular", # global (seasonal)
                    # longitude_padding="zero", # creates artifacts near the border
                    # longitude_padding = "replicate", # regional (weather)
                ),

                # net_name="ConvNeXtTransformerUNet",
                # convnext_kwargs=dict(
                #     encoder_depths=(1, 1, 1),
                #     decoder_depths=(1, 1),
                #     dims=(8, 16, 32),
                #     drop_path_rate=0.0,
                #     layer_scale_init_value=1e-6,
                #     stem_stride=1,

                #     transformer_depth=0, # disable transform block
                #     # transformer_depth=1, # enable depth 1 transform block
                #     transformer_heads=8,
                #     transformer_mlp_ratio=4.0,
                #     transformer_dropout=0.0,

                #     refinement_depth=2,

                #     # zero_init_output=True,
                # ),

                # convnext_kwargs = dict(
                #     encoder_depths=(2, 2, 3, 3),
                #     decoder_depths=(2, 2, 2),
                #     dims=(32, 64, 128, 256),
                #     stem_stride=1,

                #     drop_path_rate=0.1,
                #     layer_scale_init_value=1e-6,

                #     transformer_depth=1,
                #     transformer_heads=8,
                #     transformer_mlp_ratio=4.0,
                #     transformer_dropout=0.0,

                #     refinement_depth=2,

                #     # zero_init_output=True,
                # ),

                # Loss
                # loss_name="MSELoss",
                # loss_kwargs={},

                # loss_name="MaskedMSELoss",
                # loss_kwargs=dict(
                #     eps=1e-8,
                # ),

                # loss_name="GeoMSELoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     eps=1e-8,
                # ),

                loss_name="GeoMaskedMSELoss", # latitudes are injected automatically
                loss_kwargs=dict(
                    eps=1e-8,
                ),

                # loss_name="HuberLoss",
                # loss_kwargs=dict(
                #     delta=2.0,
                # ),

                # loss_name="VarNormMaskMSELoss",
                # loss_kwargs=dict(
                #     eps=1e-8,
                # ),

                # loss_name="GeoMaskedMSEMultiScaleLoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     scales_degrees=(30.0, 60.0, 120.0), # scales_degrees are converted automatically to pool_kernel_sizes
                #     scale_weights=(0.1, 0.4, 0.5),
                #     lambda_multiscale=0.5,
                #     lambda_batch_mean=1.0,
                #     lambda_identity=0.5,
                #     pool_stride=3,
                #     eps=1e-8,
                # ),

                # loss_name="SpatialCVaRMSELoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     spatial_patch_size_degrees=10.0, # spatial_patch_size_degrees is converted automatically to patch_size
                #     cvar_fraction=0.2,
                #     lambda_cvar=0.2,
                #     eps=1e-8,
                # ),

                # loss_name="SpatialDegradationMSELoss", # latitudes are injected automatically
                # loss_kwargs=dict(
                #     # Geographic size of each spatial patch used to compare
                #     # corrected-model MSE against the zero-residual baseline MSE.
                #     # Automatically converted to a grid-cell patch_size.
                #     spatial_patch_size_degrees=10.0,
                #     # Strength of the spatial degradation penalty relative to the
                #     # global GeoMaskedMSE term. Larger values more strongly discourage
                #     # local regions from becoming worse than the baseline forecast.
                #     lambda_degradation=0.2,
                #     # Fraction of spatial patches used for the degradation penalty.
                #     # 0.2 means the loss focuses on the worst 20% of patches according
                #     # to relative degradation.
                #     degradation_fraction=0.2,
                #     # Stabilizes relative degradation where baseline patch MSE is very
                #     # small. The denominator is floored at 2% of the mean baseline
                #     # patch MSE, avoiding excessively large relative penalties.
                #     relative_floor_fraction=0.02,
                #     # Numerical stability constant used in divisions and clamping.
                #     eps=1e-8,
                # ),

                # init_learning_rate=1e-4,
                init_learning_rate=1e-3,
                # weight_decay=1e-3,
                weight_decay=1e-4,
                # weight_decay=0,
                batch_size=16,
                target_realization_avg=False,
                fill_nan_value=0.0,
                torch_mask="target",
                training_norm="BatchNorm2d", # ignored for convnext (uses only LayerNorm)
                # training_norm="GroupNorm",
                # training_norm="LayerNorm", # unsupported for SmaAt UNet
                train_fraction=0.90,
                accumulate_grad_batches=2,
                max_epochs=50,
                early_stopping_patience=20,

                torch_workers=0,
                trainer_precision="bf16-mixed" if accelerator == "gpu" else "32-true",
            )

            base_settings = {
                "seasonal": seasonal_settings,
                "weather": weather_settings,
            }[EXPERIMENT_TYPE]

            # --------------------------------------------------
            # Generate ablation configurations
            # --------------------------------------------------

            ablation_settings = list(
                generate_ablation_settings(
                    base_settings,
                    ABLATIONS,
                    mode=ABLATION_MODE,
                )
            )

            # Extra experiments
            # if EXPERIMENT_TYPE == "weather":
            #     fixed_experiments = {
            #         "fixed_centered": (273.15, 1.0),
            #         "fixed_standardized": (273.15, 20.0),
            #     }

            #     for name, (mean, std) in fixed_experiments.items():
            #         ablation_settings.append(
            #             (
            #                 name,
            #                 replace(
            #                     base_settings,
            #                     normalization_mode="fixed",
            #                     fixed_input_mean=mean,
            #                     fixed_input_std=std,
            #                     fixed_target_mean=mean,
            #                     fixed_target_std=std,
            #                 ),
            #             )
            #         )

            total_configs = len(ablation_settings)

            if ABLATIONS:
                # Check for collisions
                paths = [
                    replace(
                        s,
                        extra_suffix_folder=(
                            f"{s.extra_suffix_folder}_{name}".strip("_")
                            if name
                            else s.extra_suffix_folder
                        ),
                    ).exp_dir
                    for name, s in ablation_settings
                ]

                if len(paths) != len(set(paths)):
                    raise ValueError("Ablation configurations produce duplicate output paths")

                print("=" * 80)
                print(
                    f"Generated {total_configs} configurations "
                    f"for variable={var}, region={region_name}"
                )
                print(f"Ablation mode: {ABLATION_MODE}")
                print("=" * 80)

            # --------------------------------------------------
            # Run configurations
            # --------------------------------------------------

            for index, (ablation_name, s) in enumerate(
                ablation_settings,
                start=1,
            ):
                s = replace(
                    s,
                    extra_suffix_folder=(
                        f"{s.extra_suffix_folder}_{ablation_name}".strip("_")
                        if ablation_name
                        else s.extra_suffix_folder
                    ),
                )

                print("=" * 80)
                print(f"Variable: {s.var_fc}")
                print(f"Region: {s.region_name}")
                if ABLATIONS:
                    print(f"Ablation: {ablation_name}")
                print(f" Configuration {index}/{total_configs}")
                print(f" Output: {s.exp_dir}")
                print("=" * 80)

                train(
                    s,
                    dry_run=DRY_RUN,
                    force_retrain=FORCE_RETRAIN,
                    force_test=FORCE_TEST,
                    interpolate_analysis=False if EXPERIMENT_TYPE=="weather" else True,
                )

# ==========================================================
# Train
# ==========================================================

def train(
    s: Settings,
    *,
    dry_run: bool = False,
    force_retrain: bool = False,
    force_test: bool = False,
    interpolate_analysis: bool = False,
    log_monthly: bool = False,
    debug_month_sampler: bool = False,
) -> None:
    logger = configure_logging()

    logger.print("=" * 80)
    logger.print(
        f"Starting training for "
        f"variable={s.var_fc}, "
        f"region={s.region_name}"
    )
    logger.print(
        f"Experiment: {s.output_name}"
    )
    logger.print(
        f"Lead times: {s.leadtimes} {s.leadtime_unit.value}"
    )
    logger.print(
        f"Training subsamples: {s.train_subsamples}"
    )
    logger.print("=" * 80)

    accelerator, device = resolve_accelerator_and_device()

    if accelerator == "gpu":
        torch.set_float32_matmul_precision("high")

    dataset_kwargs = {
        "target_realization_avg": s.target_realization_avg,
        "channel_representation": s.channel_representation,
        "init_period_dim": s.init_period_dim,
        "output_realizations": s.output_realizations,
        "torch_mask": s.torch_mask,
        "fill_nan_value": s.fill_nan_value,
        "sample_target_mean": s.sample_target_mean,
        "sample_target_std": s.sample_target_std,
    }

    s.make_dirs()

    config_differences = s.check_existing_config()

    if config_differences:
        logger.print(
            "[yellow]Existing experiment configuration differs "
            "from the current configuration:[/yellow]"
        )

        for name, (old_value, new_value) in config_differences.items():
            logger.print(
                f"  {name}: "
                f"[red]{old_value!r}[/red] -> "
                f"[green]{new_value!r}[/green]"
            )

        if not force_retrain:
            raise RuntimeError(
                "Experiment configuration has changed. "
                "Set force_retrain=True to replace the existing experiment."
            )

        logger.print(
            "[yellow]force_retrain=True: accepting the new "
            "configuration and retraining the experiment.[/yellow]"
        )

    s.save_config()

    if dry_run:
        return

    neural_members: tuple[NeuralMember | None, ...] = (
        s.neural_members
        if s.neural_ensemble
        else (None,)
    )

    train_pred_paths: list[PredictionRecord] = []
    val_pred_paths: list[PredictionRecord] = []
    test_pred_paths: list[PredictionRecord] = []

    if s.regional_training:
        region_boxes = make_regional_boxes(
            full_region=s.region,
            lat_size=s.regional_training_lat_size,
            lon_size=s.regional_training_lon_size,
        )
    else:
        region_boxes = [{s.region_name: s.region}]

    if s.separate_training_by_init_period is None:
        total_exps = len(region_boxes) * len(s.leadtimes)
    elif s.separate_training_by_init_period == ClimPeriod.MONTH:
        total_exps = len(region_boxes) * len(s.leadtimes) * 12
    else:
        raise NotImplementedError(
            "Currently only monthly separate training is supported."
        )

    if (
        s.temporal_evolution_encoding
        and s.split_strategy != "explicit"
    ):
        raise NotImplementedError("Temporal evolution encoding currently requires split_strategy='explicit'")

    current_exp = 0

    # TODO understand and possibly simplify this section
    # Dataset preparation is expensive (Zarr opening, period/leadtime selection,
    # interpolation, climatology and target construction). Build it once per
    # leadtime for the full requested domain, then create cheap spatial/monthly
    # xarray views for the individual experiments.
    for lt in s.leadtimes:
        explicit_split = s.split_strategy == "explicit"
        train_end = s.train_end if explicit_split else s.val_end

        # First resolve completed experiments without touching the input data.
        # Pending entries keep their experiment number so progress reporting is
        # unchanged even when only part of a run needs to be resumed.
        pending_experiments: list[
            tuple[int, str, dict[str, tuple[float, float]] | None, str | None]
        ] = []

        for regional_entry in region_boxes:
            if len(regional_entry) != 1:
                raise ValueError(
                    "Each regional entry must contain exactly one region"
                )

            regional_name, regional_location = next(
                iter(regional_entry.items())
            )

            if s.separate_training_by_init_period is None:
                init_periods = [None]
            elif s.separate_training_by_init_period == ClimPeriod.MONTH:
                init_periods = list(range(1, 13))
            else:
                raise NotImplementedError(
                    "Currently only monthly separate training is supported."
                )

            for init_period in init_periods:
                exp_name = f"exp_{lt}_{s.leadtime_unit.value}"

                if init_period is not None:
                    exp_name += (
                        f"_{s.separate_training_by_init_period.value}_"
                        f"{init_period}"
                    )

                if s.regional_training:
                    exp_name += f"_{regional_name}"

                current_exp += 1
                exp_number = current_exp

                # Check exp is complete
                complete = (
                    not force_retrain
                    and not force_test
                    and all(
                        experiment_is_complete(
                            s,
                            exp_name,
                            explicit_split=explicit_split,
                            member=member,
                        )
                        for member in neural_members
                    )
                )

                if not complete:
                    pending_experiments.append(
                        (
                            exp_number,
                            regional_name,
                            regional_location,
                            init_period,
                        )
                    )
                    continue

                logger.print(
                    f"[green]Skipping experiment "
                    f"{exp_number}/{total_exps}: {exp_name} "
                    f"is already complete.[/green]"
                )

                for member in neural_members:
                    train_store, val_store, test_store = experiment_stores(
                        s,
                        exp_name,
                        member=member,
                    )

                    train_pred_paths.append(
                        (int(lt), init_period, regional_name, member, train_store)
                    )

                    if explicit_split:
                        val_pred_paths.append(
                            (int(lt), init_period, regional_name, member, val_store)
                        )

                    test_pred_paths.append(
                        (int(lt), init_period, regional_name, member, test_store)
                    )

        if not pending_experiments:
            continue

        # Regional training needs raw xarray pairs so every region can be a cheap
        # spatial view of this common leadtime dataset. Per-period training needs
        # the same for cheap monthly views.
        defer_dataset_creation = (
            s.regional_training
            or s.separate_training_by_init_period is not None
        )

        dataset_d: LeadtimeDatasets | None = None
        regional_views: dict[
            str,
            tuple[
                XarrayPair,
                XarrayPair | None,
                XarrayPair,
                xr.Dataset | None,
                xr.Dataset | None,
            ],
        ] = {}

        orography_ds = None
        try:
            orography_ds = (
                xr.open_zarr(s.orography_path)
                if s.orography_encoding and s.orography_path is not None
                else None
            )

            forecast_vars = [
                s.var_fc,
                *s.extra_input_variables,
            ]

            if len(forecast_vars) != len(set(forecast_vars)):
                raise ValueError("Duplicate forecast input variables")

            dataset_d = make_train_test_datasets_for_leadtime(
                forecast_ds_path=[
                    s.input_fc,
                    *s.extra_input_fc,
                ],
                analysis_ds_path=s.input_an,
                leadtime=lt,
                leadtime_unit=LeadtimeUnit(s.leadtime_unit),
                train_start=s.train_start,
                train_end=train_end,
                val_start=s.val_start if explicit_split else None,
                val_end=s.val_end if explicit_split else None,
                test_start=s.test_start,
                test_end=s.test_end,
                target_mode=s.target_mode,
                clim_period=s.clim_period,
                forecast_vars=forecast_vars,
                analysis_vars=[s.var_an],
                # Build once for the complete requested domain. Individual
                # regional boxes are selected below as cheap xarray views.
                region=s.region,
                dataset_kwargs=dataset_kwargs,
                temporal_evolution_encoding=s.temporal_evolution_encoding,
                climatology_encoding=s.climatology_encoding,
                climatology_error_encoding=s.climatology_error_encoding,
                seasonal_encoding=(
                    s.seasonal_encoding
                    and s.channel_representation != "init_period"
                ),
                ensemble_encoding=s.ensemble_encoding,
                spatial_encoding=s.spatial_encoding,
                orography_encoding=s.orography_encoding,
                orography_ds=orography_ds,
                input_realization_avg=s.input_realization_avg,
                interpolate_analysis=interpolate_analysis,
                materialize=False,
                separate_training_by_init_period=(
                    s.separate_training_by_init_period
                ),
                defer_dataset_creation=defer_dataset_creation,
            )

            for (
                exp_number,
                regional_name,
                regional_location,
                init_period,
            ) in pending_experiments:
                exp_name = f"exp_{lt}_{s.leadtime_unit.value}"

                if init_period is not None:
                    exp_name += (
                        f"_{s.separate_training_by_init_period.value}_"
                        f"{init_period}"
                    )

                if s.regional_training:
                    exp_name += f"_{regional_name}"

                if defer_dataset_creation:
                    train_pair = dataset_d["train"]
                    val_pair = dataset_d["val"]
                    test_pair = dataset_d["test"]

                    if isinstance(train_pair, XarrayDataset):
                        raise TypeError("Expected raw train xarray pair")
                    if isinstance(test_pair, XarrayDataset):
                        raise TypeError("Expected raw test xarray pair")
                    if (
                        val_pair is not None
                        and isinstance(val_pair, XarrayDataset)
                    ):
                        raise TypeError("Expected raw validation xarray pair")

                    # Select/filter each region only once per leadtime. The
                    # resulting datasets remain lazy views backed by the common
                    # leadtime datasets. Region-specific valid-sample filtering
                    # preserves the behavior of the previous region-first path.
                    if regional_name not in regional_views:
                        regional_train_pair = select_region_pair(
                            train_pair,
                            regional_location,
                        )
                        regional_test_pair = select_region_pair(
                            test_pair,
                            regional_location,
                        )
                        regional_val_pair = (
                            select_region_pair(val_pair, regional_location)
                            if val_pair is not None
                            else None
                        )

                        train_x, train_y = drop_zero_valid_target_samples(
                            regional_train_pair["x"],
                            regional_train_pair["y"],
                            label=f"train ({regional_name})",
                        )
                        test_x, test_y = drop_zero_valid_target_samples(
                            regional_test_pair["x"],
                            regional_test_pair["y"],
                            label=f"test ({regional_name})",
                        )

                        regional_train_pair = {"x": train_x, "y": train_y}
                        regional_test_pair = {"x": test_x, "y": test_y}

                        if regional_val_pair is not None:
                            val_x, val_y = drop_zero_valid_target_samples(
                                regional_val_pair["x"],
                                regional_val_pair["y"],
                                label=f"validation ({regional_name})",
                            )
                            regional_val_pair = {"x": val_x, "y": val_y}

                        regional_x_clim = (
                            select_region(
                                dataset_d["x_clim"],
                                regional_location,
                            )
                            if dataset_d["x_clim"] is not None
                            else None
                        )
                        regional_y_clim = (
                            select_region(
                                dataset_d["y_clim"],
                                regional_location,
                            )
                            if dataset_d["y_clim"] is not None
                            else None
                        )

                        regional_views[regional_name] = (
                            regional_train_pair,
                            regional_val_pair,
                            regional_test_pair,
                            regional_x_clim,
                            regional_y_clim,
                        )
                    else:
                        (
                            regional_train_pair,
                            regional_val_pair,
                            regional_test_pair,
                            regional_x_clim,
                            regional_y_clim,
                        ) = regional_views[regional_name]

                    if init_period is None:
                        train_dataset = XarrayDataset(
                            regional_train_pair["x"],
                            regional_train_pair["y"],
                            **dataset_kwargs,
                        )
                        test_dataset = XarrayDataset(
                            regional_test_pair["x"],
                            regional_test_pair["y"],
                            **dataset_kwargs,
                        )
                        val_dataset = (
                            XarrayDataset(
                                regional_val_pair["x"],
                                regional_val_pair["y"],
                                **dataset_kwargs,
                            )
                            if regional_val_pair is not None
                            else None
                        )
                    else:
                        month = int(init_period)
                        logger.print(
                            f"Generating datasets for initialization month {month}"
                        )

                        train_dataset = make_init_month_dataset(
                            regional_train_pair["x"],
                            regional_train_pair["y"],
                            month,
                            dataset_kwargs=dataset_kwargs,
                        )
                        test_dataset = make_init_month_dataset(
                            regional_test_pair["x"],
                            regional_test_pair["y"],
                            month,
                            dataset_kwargs=dataset_kwargs,
                        )

                        val_dataset = None
                        if regional_val_pair is not None:
                            val_dataset = make_init_month_dataset(
                                regional_val_pair["x"],
                                regional_val_pair["y"],
                                month,
                                dataset_kwargs=dataset_kwargs,
                            )

                    x_clim = regional_x_clim
                    y_clim = regional_y_clim
                else:
                    train_dataset = dataset_d["train"]
                    val_dataset = dataset_d["val"]
                    test_dataset = dataset_d["test"]

                    if not isinstance(train_dataset, XarrayDataset):
                        raise TypeError("Expected a full training XarrayDataset")
                    if not isinstance(test_dataset, XarrayDataset):
                        raise TypeError("Expected a full test XarrayDataset")
                    if (
                        val_dataset is not None
                        and not isinstance(val_dataset, XarrayDataset)
                    ):
                        raise TypeError(
                            "Expected a full validation XarrayDataset"
                        )

                    x_clim = dataset_d["x_clim"]
                    y_clim = dataset_d["y_clim"]

                for member in neural_members:
                    if (
                        not force_retrain
                        and not force_test
                        and experiment_is_complete(
                            s,
                            exp_name,
                            explicit_split=explicit_split,
                            member=member,
                        )
                    ):
                        train_store, val_store, test_store = experiment_stores(
                            s,
                            exp_name,
                            member=member,
                        )

                    else:
                        train_store, val_store, test_store = _core_train(
                            s=s,
                            exp_name=exp_name,
                            region_name=regional_name,
                            exp_ratio=(exp_number, total_exps),
                            train_dataset=train_dataset,
                            val_dataset=val_dataset,
                            test_dataset=test_dataset,
                            x_clim=x_clim,
                            y_clim=y_clim,
                            source_initialization_times=dataset_d["source_initialization_times"],
                            force_retrain=force_retrain,
                            force_test=force_test,
                            dry_run=dry_run,
                            interpolate_analysis=interpolate_analysis,
                            device=device,
                            accelerator=accelerator,
                            leadtime=lt,
                            close_datasets=False,
                            train_subsamples=s.train_subsamples,
                            val_subsamples=s.val_subsamples,
                            log_monthly=log_monthly,
                            debug_month_sampler=debug_month_sampler,
                            member=member,
                        )

                    train_pred_paths.append(
                        (int(lt), init_period, regional_name, member, train_store)
                    )

                    if val_dataset is not None:
                        val_pred_paths.append(
                            (int(lt), init_period, regional_name, member, val_store)
                        )

                    test_pred_paths.append(
                        (int(lt), init_period, regional_name, member, test_store)
                    )

                for dataset in (train_dataset, val_dataset, test_dataset):
                    if dataset is not None:
                        dataset.transform_x = None
                        dataset.transform_y = None

                if defer_dataset_creation:
                    del train_dataset, val_dataset, test_dataset
                    del x_clim, y_clim
                    gc.collect()

        finally:
            regional_views.clear()

            if dataset_d is not None:
                for key in ("train", "val", "test"):
                    dataset = dataset_d[key]

                    if dataset is None:
                        continue

                    if isinstance(dataset, XarrayDataset):
                        datasets = (
                            dataset.input_ds,
                            dataset.target_ds,
                        )
                    else:
                        datasets = (
                            dataset["x"],
                            dataset["y"],
                        )

                    for ds in datasets:
                        try:
                            ds.close()
                        except Exception:
                            pass

                for clim_ds in (
                    dataset_d["x_clim"],
                    dataset_d["y_clim"],
                ):
                    if clim_ds is not None:
                        try:
                            clim_ds.close()
                        except Exception:
                            pass

                del dataset_d

            if orography_ds is not None:
                try:
                    orography_ds.close()
                except Exception:
                    pass

            gc.collect()

    # Combine leadtimes, regions and initialization periods
    _combine_predictions(
        s=s,
        data_type="train",
        pred_records=train_pred_paths,
    )

    if val_pred_paths:
        _combine_predictions(
            s=s,
            data_type="val",
            pred_records=val_pred_paths,
        )

    _combine_predictions(
        s=s,
        data_type="test",
        pred_records=test_pred_paths,
    )

    # Combine normalized input, target and prediction
    if SAVE_NORMALIZED_FIELDS:
        for data_type, records in (
            ("train", train_pred_paths),
            ("val", val_pred_paths),
            ("test", test_pred_paths),
        ):
            if not records:
                continue

            normalized_records = [
                (
                    leadtime,
                    init_period,
                    regional_name,
                    member,
                    path.with_name(
                        f"{path.stem}_normalized.zarr"
                    ),
                )
                for leadtime, init_period, regional_name, member, path in records
            ]

            missing = [
                path
                for _, _, _, _, path in normalized_records
                if not path.exists()
            ]

            if missing:
                raise FileNotFoundError(
                    f"Missing normalized fields for {data_type}: "
                    f"{missing}"
                )

            _combine_predictions(
                s=s,
                data_type=data_type,
                pred_records=normalized_records,
                output_suffix="normalized",
            )

# ==========================================================
# Core train functionality
# ==========================================================

def _core_train(
    s: Settings,
    exp_name: str,
    region_name: str,
    exp_ratio: tuple[int, int],
    train_dataset: XarrayDataset,
    val_dataset: XarrayDataset | None,
    test_dataset: XarrayDataset,
    x_clim: xr.Dataset | None,
    y_clim: xr.Dataset | None,
    source_initialization_times: Mapping[str, Sequence],
    force_retrain: bool,
    force_test: bool,
    dry_run: bool,
    interpolate_analysis: bool,
    device: torch.device,
    accelerator: str,
    leadtime: int | float | str,
    log_monthly: bool = False,
    close_datasets: bool = True,
    train_subsamples: int | None = None,
    val_subsamples: int | None = None,
    debug_month_sampler: bool = False,
    member: NeuralMember | None = None,
):
    # ----------------------------------------------------------
    # Startup
    # ----------------------------------------------------------

    # Neural ensemble setup
    suffix = neural_member_suffix(member)
    member_seed = (
        member[0]
        if member is not None
        else s.seed
    )
    L.seed_everything(member_seed, workers=True)

    # Create exp dirs
    exp_dir = s.exp_dir / exp_name
    weights_dir = exp_dir / "weights"
    checkpoints_dir = exp_dir / "checkpoints"
    log_file = exp_dir / "logs" / f"run{suffix}.log"

    for directory in (
        weights_dir,
        checkpoints_dir,
        log_file.parent,
    ):
        directory.mkdir(exist_ok=True, parents=True)

    # Start logging
    logger = get_logger()
    file_handler = add_file_handler(
        logger,
        log_file,
        external_loggers=(
            "lightning.pytorch",
        ),
    )

    # Raise early for SpatialDegradationMSELoss special target requirement
    if (
        s.loss_name == "SpatialDegradationMSELoss"
        and s.target_mode not in {
            "residual",
            "residual_realization",
            "anomaly_residual",
            "anomaly_residual_realization",
        }
    ):
        raise ValueError(
            "SpatialDegradationMSELoss requires a residual target mode."
        )

    # Tensorboard
    tb_logger = TensorBoardLogger(
        save_dir=s.exp_dir / "tensorboard",
        name=f"{exp_name}{suffix}",
        version="",
        default_hp_metric=False,
        # log_graph=True,
    )

    tb_logger.log_hyperparams(
        {
            "leadtime": leadtime,
            "network": s.net_name,
            "loss": s.loss_name,
            "learning_rate": s.init_learning_rate,
            "weight_decay": s.weight_decay,
            "batch_size": s.batch_size,
            "effective_batch_size": (
                s.batch_size * s.accumulate_grad_batches
            ),
            "normalization": s.normalization,
            "normalization_input_mean": s.normalization_input_mean,
            "normalization_input_std": s.normalization_input_std,
            "normalization_target_mean": s.normalization_target_mean,
            "normalization_target_std": s.normalization_target_std,
            "sample_target_mean": s.sample_target_mean,
            "sample_target_std": s.sample_target_std,
            "temporal_evolution_encoding": str(s.temporal_evolution_encoding),
            "seasonal_encoding": s.seasonal_encoding,
            "target_mode": s.target_mode,
            "neural_seed": member_seed,
            "neural_repeat": member[1] if member is not None else 0,
        }
    )

    # Initialize
    train_trainer = None
    test_trainer = None
    model = None
    train_datamodule = None
    success = False

    try:
        logger.print("=" * 80)
        logger.print(
            f"Starting experiment {exp_name} "
            f"({exp_ratio[0]} / {exp_ratio[1]})"
        )

        if member is not None:
            member_index = s.neural_members.index(member) + 1

            logger.print(
                f"Neural member {member_index}/{len(s.neural_members)} "
                f"(seed={member[0]}, repeat={member[1]})"
            )

        logger.print("Lead time:", leadtime)

        # Set weight file names
        weights_file = weights_dir / f"weights{suffix}.ckpt"
        last_checkpoint = checkpoints_dir / f"last{suffix}.ckpt"

        # Set Zarr file names
        train_store, val_store, test_store = experiment_stores(
            s,
            exp_name,
            member=member,
        )

        normalized_stores = [
            path.with_name(f"{path.stem}_normalized.zarr")
            for path in (
                train_store,
                test_store,
                *([val_store] if val_dataset is not None else []),
            )
        ]

        # Logic flow
        training_complete_file = exp_dir / f"training_complete{suffix}" # state file name

        should_train = (
            force_retrain
            or not training_complete_file.exists()
        )

        should_test = (
            force_retrain
            or force_test
            or not train_store.exists()
            or not test_store.exists()
            or (
                val_dataset is not None
                and not val_store.exists()
            )
            or (
                SAVE_NORMALIZED_FIELDS
                and any(not path.exists() for path in normalized_stores)
            )
        )

        if force_retrain:
            logger.print(f"[yellow]Force retrain enabled for leadtime {leadtime}.[/yellow]")
            weights_file.unlink(missing_ok=True)
            last_checkpoint.unlink(missing_ok=True)
            training_complete_file.unlink(missing_ok=True)

        # Calculate latitudes for loss, net and metrics
        lat_dim = train_dataset.target_ds.earthml.guessed_dims.latitude
        latitudes = torch.as_tensor(
            train_dataset.target_ds[lat_dim].values,
            dtype=torch.float32,
        )

        # ----------------------------------------------------------
        # Loss
        # ----------------------------------------------------------

        # Grid-dependent loss configuration
        grid_spacing = abs(
            float(
                train_dataset.target_ds[lat_dim]
                .diff(lat_dim)
                .median()
                .values
            )
        )

        loss_kwargs = dict(s.loss_kwargs)

        losses_with_latitudes = {
            "GeoMSELoss",
            "GeoMaskedMSELoss",
            "GeoMaskedMSEMultiScaleLoss",
            "SpatialCVaRMSELoss",
            "SpatialDegradationMSELoss",
        }

        if s.loss_name in losses_with_latitudes:
            loss_kwargs["latitudes"] = latitudes

        if "spatial_patch_size_degrees" in loss_kwargs:
            spatial_patch_size_degrees = float(
                loss_kwargs.pop("spatial_patch_size_degrees")
            )
            if spatial_patch_size_degrees <= 0:
                raise ValueError(
                    "spatial_patch_size_degrees must be positive"
                )
            loss_kwargs["patch_size"] = max(
                1,
                round(spatial_patch_size_degrees / grid_spacing),
            )

        if s.loss_name == "GeoMaskedMSEMultiScaleLoss":
            if "scales_degrees" not in loss_kwargs:
                raise ValueError(
                    "GeoMaskedMSEMultiScaleLoss requires "
                    "loss_kwargs['scales_degrees']"
                )

            scales_degrees = loss_kwargs.pop("scales_degrees")
            pool_kernel_sizes = []

            for scale_degrees in scales_degrees:
                kernel_size = max(
                    3,
                    round(float(scale_degrees) / grid_spacing),
                )

                if kernel_size % 2 == 0:
                    kernel_size += 1

                pool_kernel_sizes.append(kernel_size)

            loss_kwargs["pool_kernel_sizes"] = tuple(
                pool_kernel_sizes
            )

        base_loss_params = {
            "loss": loss_kwargs,
            "net": {},
        }

        # ----------------------------------------------------------
        # Torch model init
        # ----------------------------------------------------------

        # Set input channels
        n_channels = train_dataset.x.shape[1]
        n_classes = train_dataset.y.shape[1] # TODO not sure this works if realization_as_channel is True

        # Initialize model args with defaults that will be overwritten by s.extra_net_kwargs
        longitude_padding = "circular" if region_name=="World" else "replicate"
        common_net_kwargs = {
            "learning_rate": s.init_learning_rate,
            "weight_decay": s.weight_decay,
            "loss": s.loss_name,
            "loss_params": base_loss_params,
            "norm": s.training_norm,
            "supervised": True,
            "latitudes": latitudes,
            "n_channels": n_channels,
            "n_classes": n_classes,
            "longitude_padding": longitude_padding,
            "zero_init_output": True if s.target_mode in (
                "residual",
                "residual_realization",
                "anomaly_residual",
                "anomaly_residual_realization",
            ) else False,
        }

        net_kwargs = {
            **common_net_kwargs,
            **s.extra_net_kwargs,
        }

        # Init model
        model = build_net(
            name=s.net_name,
            **net_kwargs,
        ).to(device)

        # ----------------------------------------------------------
        # Datamodule init
        # ----------------------------------------------------------

        # Create train datamodule including train and validation dataset split logic
        train_datamodule = SplitDataModule(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            train_fraction=s.train_fraction,
            batch_size=s.batch_size,
            seed=member_seed,
            num_workers=s.torch_workers,
            split_strategy=s.split_strategy,
            shuffle_train=s.shuffle_train_batch,
            pin_memory=None, # True if CUDA available
            persistent_workers=None, # True if num_workers > 0
            drop_last_train=False,
            group_batches_by_month=False,
            # group_batches_by_month=(s.normalization == "monthly"),
            train_subsamples=train_subsamples,
            val_subsamples=val_subsamples,
        )

        # Triger setup(stage="fit") in SplitDataModule to get indices (normally L.Trainer calls it internally later)
        train_datamodule.setup("fit")

        # ----------------------------------------------------------
        # Normalization
        # ----------------------------------------------------------

        if s.normalization != "full":
            raise NotImplementedError(
                "Monthly normalization has not yet been migrated."
            )

        # Normalize
        normalize_input = Normalize(
            mean=s.normalization_input_mean,
            std=s.normalization_input_std,
        ).fit(
            train_datamodule.train_dataset,
            dim="x",
        )

        normalize_target = Normalize(
            mean=s.normalization_target_mean,
            std=s.normalization_target_std,
        ).fit(
            train_datamodule.train_dataset,
            dim="y",
        )

        # Source of dynamic target normalization statistics
        train_dataset.sample_target_mean = s.sample_target_mean
        train_dataset.sample_target_std = s.sample_target_std

        if val_dataset is not None:
            val_dataset.sample_target_mean = s.sample_target_mean
            val_dataset.sample_target_std = s.sample_target_std

        # Attach transformations
        train_datamodule.train_dataset.transform_x = normalize_input
        train_datamodule.train_dataset.transform_y = normalize_target

        if train_datamodule.val_dataset is not None:
            train_datamodule.val_dataset.transform_x = normalize_input
            train_datamodule.val_dataset.transform_y = normalize_target

        # ----------------------------------------------------------
        # Debug info
        # ----------------------------------------------------------

        # DEBUG dataset sample
        # dataset = train_datamodule.train_dataset

        # # Raw sample (before normalization)
        # x_raw = dataset.x[0].clone()
        # y_raw = dataset.y[0].clone()

        # # Transformed sample (after normalization)
        # x, y, mask, month = dataset[0]

        # print(f"\nSample 0 | month={month} | valid={mask.float().mean():.2%}")
        # print(f"Input: {tuple(x.shape)} | Target: {tuple(y.shape)}")

        # for label, raw, transformed, channels in (
        #     ("INPUT", x_raw, x, dataset.tensor_input_channels),
        #     ("TARGET", y_raw, y, dataset.target_channels),
        # ):
        #     print(f"\n{label}")
        #     for i, channel in enumerate(channels):
        #         a = raw[i]
        #         b = transformed[i]
        #         print(
        #             f"{i:2d} {channel.name:35s} "
        #             f"normalize={str(channel.normalize):5s} "
        #             f"raw={a.mean():8.3f} ± {a.std():7.3f} "
        #             f"norm={b.mean():8.3f} ± {b.std():7.3f} "
        #             f"Δ={(b - a).abs().mean():8.3f}"
        #         )

        # Get indices for print info
        train_idx = train_datamodule.train_indices
        val_idx = train_datamodule.val_indices

        if debug_month_sampler:
            loader = train_datamodule.train_dataloader()
            dataset = train_datamodule.train_dataset

            time_dim = dataset.input_ds.earthml.guessed_dims.time
            times_base = dataset.input_ds[time_dim].values

            realization_dim = dataset.input_ds.earthml.guessed_dims.realization

            if (
                realization_dim is not None
                and realization_dim in dataset.input_ds.dims
                and dataset.channel_representation in {"variable", "init_period"}
            ):
                n_realizations = dataset.input_ds.sizes[realization_dim]
                sample_times = np.repeat(times_base, n_realizations)
            else:
                sample_times = times_base

            if len(sample_times) != len(dataset):
                raise RuntimeError(
                    f"Cannot align sample times: "
                    f"{len(sample_times)=}, {len(dataset)=}"
                )

            for batch_index, batch_indices in enumerate(loader.batch_sampler):
                batch_indices = torch.as_tensor(
                    batch_indices,
                    dtype=torch.long,
                )

                months = dataset.months[batch_indices]

                times = sample_times[
                    batch_indices.cpu().numpy()
                ]

                years = pd.DatetimeIndex(times).year

                print(
                    batch_index,
                    "month:",
                    torch.unique(months).tolist(),
                    "size:",
                    len(batch_indices),
                    "unique years:",
                    len(np.unique(years)),
                    "years:",
                    np.unique(years).tolist(),
                )

                if batch_index >= 20:
                    break

        # ----------------------------------------------------------
        # Test setup
        # ----------------------------------------------------------

        # Normalize (use train-fitted normalizers)
        test_dataset.transform_x = normalize_input
        test_dataset.transform_y = normalize_target
        # test_normalize_input  = Normalize().fit(test_dataset, filepath=None, dim='x')
        # test_normalize_target = Normalize().fit(test_dataset, filepath=None, dim='y')
        # test_dataset.transform_x = test_normalize_input
        # test_dataset.transform_y = test_normalize_target

        # In test always use input stats (for sample normalization only).
        # The reasoning is that we should not have target stats available during testing
        test_dataset.sample_target_mean = "input"
        test_dataset.sample_target_std = "input"

        test_dataloader = DataLoader(
            test_dataset,
            # batch_size=1,
            # num_workers=0,
            batch_size=s.batch_size,
            num_workers=s.torch_workers,
            shuffle=False,
            pin_memory=(accelerator == "gpu"),
            persistent_workers=False,
        )

        val_test_dataloader = None
        if val_dataset is not None:
            val_test_dataloader = DataLoader(
                val_dataset, # use the full validation period, even for subsampled exp
                # batch_size=1,
                # num_workers=0,
                batch_size=s.batch_size,
                num_workers=s.torch_workers,
                shuffle=False,
                pin_memory=(accelerator == "gpu"),
                persistent_workers=False,
            )

        train_test_dataloader = DataLoader(
            train_dataset, # use the full training period, even for subsampled exp
            # batch_size=1,
            # num_workers=0,
            batch_size=s.batch_size,
            num_workers=s.torch_workers,
            shuffle=False,
            pin_memory=(accelerator == "gpu"),
            persistent_workers=False,
        )

        # ----------------------------------------------------------
        # Print recap
        # ----------------------------------------------------------

        print_training_recap(
            s=s,
            datamodule=train_datamodule,
            test_dataset=test_dataset,
            net_kwargs=net_kwargs,
            exp_ratio=exp_ratio,
            region_name=region_name,
            accelerator=accelerator,
            device=device,
            leadtime=leadtime,
            normalization_name=type(normalize_input).__name__,
            normalize_input=normalize_input,
            dry_run=dry_run,
            force_retrain=force_retrain,
            force_test=force_test,
            interpolate_analysis=interpolate_analysis,
            exp_name=exp_name,
            weights_dir=weights_dir,
            checkpoints_dir=checkpoints_dir,
            source_initialization_times=source_initialization_times,
            member=member,
        )

        # ----------------------------------------------------------
        # Train
        # ----------------------------------------------------------

        train_trainer = L.Trainer(
            max_epochs=s.max_epochs,
            accelerator=accelerator,
            devices=1,
            precision=s.trainer_precision,
            # gradient_clip_val=1.0,  # Recommended starting value (e.g., 0.5, 1.0, 5.0)
            # gradient_clip_algorithm="norm",  # "norm" for clipping by norm, "value" for clipping by value
            log_every_n_steps=1,
            logger=tb_logger,
            accumulate_grad_batches=s.accumulate_grad_batches,
            # callbacks=[],
            # enable_checkpointing=False,
            callbacks=init_callbacks(
                weights_folder_path=weights_dir,
                ckpt_folder_path=checkpoints_dir,
                patience=s.early_stopping_patience,
                suffix=suffix,
            ),
            deterministic=DETERMINISTIC,
            benchmark=False,
            # num_sanity_val_steps=0,
        )

        resume_checkpoint: str | None = None

        if should_train and not force_retrain and last_checkpoint.exists():
            resume_checkpoint = str(last_checkpoint)

        if should_train:
            if resume_checkpoint is not None:
                logger.print(
                    f"[yellow]Resuming training from {resume_checkpoint}[/yellow]"
                )

            train_trainer.fit(
                model,
                datamodule=train_datamodule,
                ckpt_path=resume_checkpoint,
            )

            # Only written when fit() returns successfully. This distinguishes
            # a completed fit from a partial run that already produced best weights
            training_complete_file.touch()
        else:
            logger.print(
                f"[green]Skipping training for leadtime {leadtime}: "
                f"training is already complete.[/green]"
            )

        test_weights: TestWeights = "best" # TODO move to settings

        checkpoint_path = resolve_test_checkpoint(
            test_weights=test_weights,
            weights_file=weights_file,
            last_checkpoint=last_checkpoint,
        )

        # Training is finished, clean up
        train_trainer.strategy.teardown()

        train_trainer = None
        train_datamodule = None
        model = None

        gc.collect()

        if accelerator == "mps":
            torch.mps.empty_cache()
        elif accelerator == "gpu":
            torch.cuda.empty_cache()

        # ----------------------------------------------------------
        # Test
        # ----------------------------------------------------------

        model = build_net(
            name=s.net_name,
            **net_kwargs,
        )

        model = type(model).load_from_checkpoint(
            checkpoint_path,
            strict=False,
            **net_kwargs,
        ).to(device)

        logger.print(
            f"Testing with {test_weights} weights"
            + (
                f": {checkpoint_path}"
                if checkpoint_path is not None
                else ""
            )
        )
        test_trainer = L.Trainer(
            accelerator=accelerator,
            devices=1,
            precision=s.trainer_precision,
            # gradient_clip_val=1.0,  # Recommended starting value (e.g., 0.5, 1.0, 5.0)
            # gradient_clip_algorithm="norm",  # "norm" for clipping by norm, "value" for clipping by value
            deterministic=DETERMINISTIC,
            benchmark=False,
        )

        # Use input normalization statistics in testing
        if normalize_target.uses_sample_stats:
            train_dataset.sample_target_mean = "input"
            train_dataset.sample_target_std = "input"

            if val_dataset is not None:
                val_dataset.sample_target_mean = "input"
                val_dataset.sample_target_std = "input"

        # Predict
        if should_test:
            _test(
                test_trainer=test_trainer,
                s=s,
                model=model,
                dataset=test_dataset,
                normalize_input=normalize_input,
                normalize_target=normalize_target,
                dataloader=test_dataloader,
                preds_store=test_store,
                latitudes=latitudes,
                an_clim=y_clim,
                fc_clim=x_clim,
                log_monthly=log_monthly,
                save_normalized=SAVE_NORMALIZED_FIELDS,
            )

            if val_test_dataloader is not None and val_dataset is not None:
                _test(
                    test_trainer=test_trainer,
                    s=s,
                    model=model,
                    dataset=val_dataset,
                    normalize_input=normalize_input,
                    normalize_target=normalize_target,
                    dataloader=val_test_dataloader,
                    preds_store=val_store,
                    latitudes=latitudes,
                    an_clim=y_clim,
                    fc_clim=x_clim,
                    log_monthly=log_monthly,
                    save_normalized=SAVE_NORMALIZED_FIELDS,
                )

            _test(
                test_trainer=test_trainer,
                s=s,
                model=model,
                dataset=train_dataset,
                normalize_input=normalize_input,
                normalize_target=normalize_target,
                dataloader=train_test_dataloader,
                preds_store=train_store,
                latitudes=latitudes,
                an_clim=y_clim,
                fc_clim=x_clim,
                log_monthly=log_monthly,
                save_normalized=SAVE_NORMALIZED_FIELDS,
            )
        else:
            logger.print(
                f"[green]Skipping testing for leadtime {leadtime}: "
                f"saved preds already exist.[/green]"
            )

        if close_datasets:
            for ds in (
                train_dataset.input_ds,
                train_dataset.target_ds,
                val_dataset.input_ds if val_dataset is not None else None,
                val_dataset.target_ds if val_dataset is not None else None,
                test_dataset.input_ds,
                test_dataset.target_ds,
            ):
                if ds is not None:
                    try:
                        ds.close()
                    except Exception:
                        pass

        del train_test_dataloader, val_test_dataloader, test_dataloader
        del train_dataset, val_dataset, test_dataset
        del normalize_input, normalize_target
        del latitudes, loss_kwargs, base_loss_params, net_kwargs

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        if (
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            torch.mps.empty_cache()

        logger.print(
            "Experiment completed successfully"
            + (
                f" (seed={member[0]}, repeat={member[1]})"
                if member is not None
                else ""
            )
        )

        success = True
        return train_store, val_store, test_store

    except Exception:
        logger.exception(
            "Experiment failed: %s%s",
            exp_name,
            f" {member}" if member is not None else "",
        )
        raise

    finally:
        for trainer in (train_trainer, test_trainer):
            if trainer is not None:
                try:
                    trainer.strategy.teardown()
                except Exception:
                    logger.exception("Trainer teardown failed")

        train_trainer = None
        test_trainer = None
        train_datamodule = None
        model = None

        try:
            tb_logger.finalize("success" if success else "failed")
        except Exception:
            logger.exception("TensorBoard finalization failed")

        remove_file_handler(logger, file_handler)

        gc.collect()

        if accelerator == "gpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        elif accelerator == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

# ==========================================================
# Utils
# ==========================================================

def neural_member_suffix(
    member: NeuralMember | None,
) -> str:
    if member is None:
        return ""

    seed, repeat = member
    return f"_seed{seed}_repeat{repeat}"


def resolve_test_checkpoint(
    *,
    test_weights: TestWeights,
    weights_file: Path,
    last_checkpoint: Path,
) -> Path | None:
    if test_weights == "current":
        return None

    checkpoint = {
        "best": weights_file,
        "last": last_checkpoint,
    }[test_weights]

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Requested {test_weights!r} checkpoint does not exist: "
            f"{checkpoint}"
        )

    return checkpoint


def compute_leadtimes(
    leadtime_value: int | float,
    leadtime_unit: LeadtimeUnit,
):
    if leadtime_unit in {LeadtimeUnit.MONTHS, LeadtimeUnit.YEARS}:
        if not float(leadtime_value).is_integer():
            raise ValueError(
                f"{leadtime_unit.value} leadtime must be an integer, "
                f"got {leadtime_value}"
            )

    if leadtime_unit == LeadtimeUnit.YEARS:
        return pd.DateOffset(years=int(leadtime_value))
    elif leadtime_unit == LeadtimeUnit.MONTHS:
        return pd.DateOffset(months=int(leadtime_value))
    elif leadtime_unit == LeadtimeUnit.DAYS:
        return pd.Timedelta(days=leadtime_value)
    elif leadtime_unit == LeadtimeUnit.HOURS:
        return pd.Timedelta(hours=leadtime_value)
    raise ValueError(f"Unsupported leadtime_unit={leadtime_unit}")


def add_or_set_leadtime(ds: xr.Dataset, lt: int) -> xr.Dataset:
    # If leadtime already exists as a dimension, select/squeeze it
    if "leadtime" in ds.dims:
        if ds.sizes["leadtime"] == 1:
            ds = ds.isel(leadtime=0, drop=True)
        else:
            raise ValueError(f"Expected one leadtime in saved prediction, got {ds.sizes['leadtime']}")

    # If leadtime exists only as a scalar coordinate or variable, remove it
    if "leadtime" in ds.coords:
        ds = ds.drop_vars("leadtime")
    elif "leadtime" in ds.data_vars:
        ds = ds.drop_vars("leadtime")

    return ds.expand_dims(leadtime=[lt])


def set_channel_metadata(
    ds: xr.Dataset,
    *,
    normalize: bool,
    temporal_offset: int | None = None,
) -> xr.Dataset:
    ds = ds.copy(deep=False)

    for name in ds.data_vars:
        ds[name].attrs = {
            **ds[name].attrs,
            "channel_normalize": normalize,
            "channel_variable": name,
            "channel_temporal_offset": temporal_offset,
        }

    return ds


def infer_initialization_frequency_from_times(
    values: Sequence,
) -> pd.DateOffset | pd.Timedelta | None:
    """Infer nominal cadence from source initialization timestamps."""
    times = pd.DatetimeIndex(values).sort_values().unique()
    if len(times) < 2:
        return None

    # Only consider monthly cadence when no month contains two runs.
    months = times.year * 12 + times.month
    month_steps = np.diff(months)
    same_clock = (times.hour == times.hour[0]).all() and (
        times.minute == times.minute[0]
    ).all()
    if np.all(month_steps > 0) and same_clock:
        step = int(pd.Series(month_steps).mode().iloc[0])
        if times.is_month_start.all():
            return pd.offsets.MonthBegin(step)
        if times.is_month_end.all():
            return pd.offsets.MonthEnd(step)
        if (times.day == times.day[0]).all():
            return pd.DateOffset(months=step)

    intervals = pd.Series(times[1:] - times[:-1])
    intervals = intervals[intervals > pd.Timedelta(0)]
    return intervals.mode().iloc[0] if not intervals.empty else None


def infer_initialization_frequency(
    ds: xr.Dataset,
) -> pd.DateOffset | pd.Timedelta | None:
    time_dim = ds.earthml.guessed_dims.time
    return infer_initialization_frequency_from_times(ds[time_dim].values)


# ==========================================================
# Encoders
# ==========================================================

def temporal_evolution_encoder(
    x_ds: xr.Dataset,
    y_ds: xr.Dataset,
    offsets: tuple[int, ...],
) -> tuple[xr.Dataset, xr.Dataset]:
    """Attach neighboring initialization forecasts, retaining only complete windows.

    Offsets are in initialization steps, not lead-time hours. Each neighbor
    belongs to the same already-selected train/val/test partition.
    """
    if not offsets:
        return x_ds, y_ds

    time_dim = x_ds.earthml.guessed_dims.time
    target_time_dim = y_ds.earthml.guessed_dims.time
    if time_dim != target_time_dim:
        raise ValueError("Input and target initialization time dimensions differ")

    times = pd.DatetimeIndex(x_ds[time_dim].values)
    target_times = pd.DatetimeIndex(y_ds[target_time_dim].values)

    if not times.equals(target_times):
        raise ValueError("Input and target initialization times must be aligned")

    if len(times) < 3 or not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Temporal encoding requires at least 3 sorted, unique initialization times")

    # Infer the forecast initialization cadence, allowing missing timestamps
    freq = pd.infer_freq(times)
    if freq is not None:
        cadence = pd.tseries.frequencies.to_offset(freq)
        expected_neighbor = lambda timestamp, offset: timestamp + offset * cadence
    else:
        diffs = np.diff(times.asi8)
        unique_diffs, counts = np.unique(diffs, return_counts=True)
        cadence_ns = int(unique_diffs[counts.argmax()])
        if cadence_ns <= 0 or counts.max() < len(diffs) / 2:
            raise ValueError("Could not infer initialization cadence reliably; supply a regular time axis")
        cadence = pd.Timedelta(cadence_ns, unit="ns")
        expected_neighbor = lambda timestamp, offset: timestamp + offset * cadence

    forecast_names = [
        name for name in x_ds.data_vars
        if x_ds[name].attrs.get("channel_temporal_offset") == 0
        and x_ds[name].attrs.get("channel_normalize", True)
    ]
    if not forecast_names:
        raise ValueError("No central forecast channels identified for temporal encoding")

    lookup = {timestamp: index for index, timestamp in enumerate(times)}

    keep = []
    neighbor_indices = {offset: [] for offset in offsets}
    for index, timestamp in enumerate(times):
        neighbors = {offset: lookup.get(expected_neighbor(timestamp, offset)) for offset in offsets}
        if any(neighbor is None for neighbor in neighbors.values()):
            continue
        keep.append(index)
        for offset, neighbor in neighbors.items():
            neighbor_indices[offset].append(neighbor)

    if not keep:
        raise ValueError(f"No complete temporal windows for offsets={offsets}")

    x_center = x_ds.isel({time_dim: keep})
    y_center = y_ds.isel({target_time_dim: keep})
    center_times = x_center[time_dim]

    extra = {}
    for offset in sorted(offsets):
        for name in forecast_names:
            channel_name = f"{name}_n{offset:+d}"
            if channel_name in x_ds.data_vars or channel_name in extra:
                raise ValueError(f"Temporal channel name collision: {channel_name}")

            neighbor = x_ds[name].isel({time_dim: neighbor_indices[offset]})
            neighbor = neighbor.assign_coords({time_dim: center_times})
            neighbor.attrs = {
                **neighbor.attrs,
                "channel_variable": x_ds[name].attrs.get("channel_variable", name),
                "channel_temporal_offset": offset,
                "channel_normalize": True,
            }
            extra[channel_name] = neighbor

    x_center = xr.merge([x_center, xr.Dataset(extra)], compat="no_conflicts")

    return x_center, y_center


def spatial_position_encoder(
    ds: xr.Dataset,
    *,
    latitude_dim: str | None = None,
    longitude_dim: str | None = None,
) -> xr.Dataset:
    """
    Add static spherical position channels.

    Channels:
        latitude_sin  = sin(latitude)
        latitude_cos  = cos(latitude)
        longitude_sin = sin(longitude)
        longitude_cos = cos(longitude)

    Latitude/longitude are interpreted in degrees.
    """

    if latitude_dim is None:
        latitude_dim = ds.earthml.guessed_dims.latitude

    if longitude_dim is None:
        longitude_dim = ds.earthml.guessed_dims.longitude

    if latitude_dim is None or latitude_dim not in ds.dims:
        raise ValueError("Could not determine latitude dimension.")

    if longitude_dim is None or longitude_dim not in ds.dims:
        raise ValueError("Could not determine longitude dimension.")

    latitude = np.deg2rad(
        ds[latitude_dim].values.astype(np.float32)
    )

    longitude = np.deg2rad(
        ds[longitude_dim].values.astype(np.float32)
    )

    spatial = xr.Dataset(
        {
            "latitude_sin": (
                (latitude_dim,),
                np.sin(latitude).astype(np.float32),
            ),
            "latitude_cos": (
                (latitude_dim,),
                np.cos(latitude).astype(np.float32),
            ),
            "longitude_sin": (
                (longitude_dim,),
                np.sin(longitude).astype(np.float32),
            ),
            "longitude_cos": (
                (longitude_dim,),
                np.cos(longitude).astype(np.float32),
            ),
        },
        coords={
            latitude_dim: ds[latitude_dim],
            longitude_dim: ds[longitude_dim],
        },
    )

    spatial = set_channel_metadata(
        spatial,
        normalize=False,
    )

    return xr.merge(
        [ds, spatial],
        compat="equals",
        join="exact",
    )

def orography_encoder(
    ds: xr.Dataset,
    oro_ds: xr.Dataset,
) -> xr.Dataset:
    """
    Add static orography channel, interpolated onto the input grid.
    """
    oro_ds = oro_ds.earthml.normalize_dims_and_coords()

    for dim in ("latitude", "longitude"):
        if dim not in ds.dims:
            raise ValueError(f"Input dataset has no {dim!r} dimension.")

        if dim not in oro_ds.dims:
            raise ValueError(f"Orography dataset has no {dim!r} dimension.")

    oro_ds = oro_ds.interp(
        latitude=ds["latitude"],
        longitude=ds["longitude"],
    )

    oro_ds = set_channel_metadata(
        oro_ds,
        normalize=True,
)

    if bool(oro_ds.to_array().isnull().any()):
        raise ValueError(
            "Orography interpolation produced NaNs. "
            "Check that the orography grid covers the input domain."
        )

    return xr.merge(
        [ds, oro_ds],
        compat="equals",
        join="exact",
    )

def seasonal_cycle_encoder(
    ds: xr.Dataset,
    *,
    leadtime: int | float,
    leadtime_unit: LeadtimeUnit,
    time_dim: str | None = None,
) -> xr.Dataset:
    if time_dim is None:
        time_dim = ds.earthml.guessed_dims.time

    if time_dim is None or time_dim not in ds.dims:
        raise ValueError("Could not determine dataset time dimension.")

    valid_times = compute_valid_times(
        ds[time_dim].values,
        leadtime_value=leadtime,
        leadtime_unit=leadtime_unit,
    )

    valid_times = pd.DatetimeIndex(valid_times)

    init_times = pd.DatetimeIndex(ds[time_dim].values)

    init_phase = (init_times.month.to_numpy() - 1) / 12.0
    init_angle = 2.0 * np.pi * init_phase

    valid_phase = (valid_times.month.to_numpy() - 1) / 12.0
    valid_angle = 2.0 * np.pi * valid_phase

    seasonal = xr.Dataset(
        {
            f"valid_sin": ((time_dim,), np.sin(valid_angle).astype(np.float32)),
            f"valid_cos": ((time_dim,), np.cos(valid_angle).astype(np.float32)),
            "init_sin": ((time_dim,), np.sin(init_angle).astype(np.float32)),
            "init_cos": ((time_dim,), np.cos(init_angle).astype(np.float32)),
        },
        coords={
            time_dim: ds[time_dim],
        },
    )

    seasonal = set_channel_metadata(
        seasonal,
        normalize=False,
    )

    return xr.merge(
        [ds, seasonal],
        compat="equals",
        join="exact",
    )


def average_input_realizations(ds: xr.Dataset) -> xr.Dataset:
    realization_dim = ds.earthml.guessed_dims.realization

    if realization_dim is None or realization_dim not in ds.dims:
        return ds

    return ds.mean(
        dim=realization_dim,
        skipna=True,
        keep_attrs=True,
    )

def ensemble_encoder(ds: xr.Dataset) -> xr.Dataset:
    realization_dim = ds.earthml.guessed_dims.realization

    # Deterministic dataset: nothing to encode.
    if realization_dim is None:
        return ds

    encoded: dict[str, xr.DataArray] = {}

    for name, da in ds.data_vars.items():
        if realization_dim not in da.dims:
            continue

        encoded[f"{name}_mean"] = da.mean(
            dim=realization_dim,
            keep_attrs=True,
            skipna=True,
        )

        encoded[f"{name}_spread"] = da.std(
            dim=realization_dim,
            keep_attrs=True,
            skipna=True,
            ddof=0,
        )

    if not encoded:
        return ds

    for channel in encoded.values():
        channel.attrs["channel_temporal_offset"] = None

    return xr.merge(
        [ds, xr.Dataset(encoded)],
        compat="equals",
        join="exact",
    )

# ==========================================================
# Dataset makers
# ==========================================================

def compute_valid_times(
    init_times,
    leadtime_value: int | float,
    leadtime_unit: LeadtimeUnit,
):
    init_times = pd.DatetimeIndex(init_times)

    leadtime = compute_leadtimes(leadtime_value, leadtime_unit)

    return init_times + leadtime

def extract_period_from_ds(
    fc_ds: xr.Dataset,
    an_ds: xr.Dataset,
    start: str,
    end: str,
    leadtime: int | float,
    leadtime_unit: LeadtimeUnit,
    interpolate_analysis: bool = True,
    materialize: bool = False,
) -> tuple[xr.Dataset, xr.Dataset]:
    time_dim = fc_ds.earthml.guessed_dims.time
    leadtime_dim = fc_ds.earthml.guessed_dims.leadtime

    # Select forecast starts and the requested leadtime
    fc_ds = fc_ds.sel({
        time_dim: slice(start, end),
        leadtime_dim: int(leadtime),
    })

    # Select valid times
    valid_times = compute_valid_times(
        fc_ds[time_dim].values,
        leadtime_value=leadtime,
        leadtime_unit=leadtime_unit,
    )

    valid_times = pd.DatetimeIndex(valid_times)
    an_ds_times = pd.DatetimeIndex(pd.to_datetime(an_ds[time_dim].values))

    ok_times = valid_times.isin(an_ds_times)

    fc_ds = fc_ds.isel({time_dim: ok_times})
    valid_times = valid_times[ok_times]

    an_ds = an_ds.sel({time_dim: valid_times})

    # Make an_ds use forecast start time as its sample axis
    an_ds = an_ds.assign_coords({
        time_dim: fc_ds[time_dim].values
    })

    if interpolate_analysis:
        lat_coord = an_ds.earthml.guessed_coords.latitude
        lon_coord = an_ds.earthml.guessed_coords.longitude

        if an_ds[lat_coord].ndim == 2 and an_ds[lon_coord].ndim == 2:
            lat = fc_ds.latitude.values
            lon = fc_ds.longitude.values

            dlat = abs(float(lat[1] - lat[0]))
            dlon = abs(float(lon[1] - lon[0]))

            lat_sign = np.sign(float(lat[-1] - lat[0]))
            lon_sign = np.sign(float(lon[-1] - lon[0]))

            an_ds = an_ds.earthml.regrid_to_rectilinear(
                region=Region(
                    name="forecast_grid",
                    lat=(
                        float(lat[0] - lat_sign * dlat / 2),
                        float(lat[-1] + lat_sign * dlat / 2),
                    ),
                    lon=(
                        float(lon[0] - lon_sign * dlon / 2),
                        float(lon[-1] + lon_sign * dlon / 2),
                    ),
                ),
                resolution=(dlat, dlon),
                vars_to_regrid=list(an_ds.data_vars),
                backend="xesmf",
            )

        else:
            an_ds = an_ds.interp(
                latitude=fc_ds.latitude,
                longitude=fc_ds.longitude,
            )

    if materialize:
        with ProgressBar():
            fc_ds = fc_ds.load()
            an_ds = an_ds.load()

    return fc_ds, an_ds


def make_leadtime_pair(
    fc_ds: xr.Dataset,
    an_ds: xr.Dataset,
    leadtime: int | float,
    leadtime_unit: LeadtimeUnit,
    start: str,
    end: str,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
    forecast_target_var: str | None = None,
    target_mode: TargetMode = "analysis",
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    temporal_evolution_encoding: tuple[int, ...] = (),
    climatology_encoding: bool = False,
    climatology_error_encoding: bool = False,
    source_times_out: dict[str, np.ndarray] | None = None,
    source_split: str | None = None,
    seasonal_encoding: bool = False,
    spatial_encoding: bool = False,
    orography_encoding: bool = False,
    orography_ds: xr.Dataset | None = None,
    ensemble_encoding: bool = False,
    input_realization_avg: bool = False,
    interpolate_analysis: bool = True,
    materialize: bool = False,
) -> tuple[xr.Dataset, xr.Dataset]:
    if input_realization_avg and ensemble_encoding:
        raise ValueError(
            "input_realization_avg and ensemble_encoding are mutually exclusive. "
            "The former retains only the ensemble mean, while the latter retains "
            "the members and adds ensemble statistics."
        )

    if input_realization_avg and target_mode in {
        "residual_realization",
        "anomaly_residual_realization",
    }:
        raise ValueError(
            f"input_realization_avg=True is incompatible with "
            f"target_mode={target_mode!r}. Use the deterministic target variant."
        )

    def _finish(x: xr.Dataset, y: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset]:
        return temporal_evolution_encoder(x, y, temporal_evolution_encoding)

    def _encode_input(ds: xr.Dataset) -> xr.Dataset:
        ds = set_channel_metadata(
            ds,
            normalize=True,
            temporal_offset=0,
        )

        if input_realization_avg:
            ds = average_input_realizations(ds)
        elif ensemble_encoding:
            ds = ensemble_encoder(ds)

        # Physical predictor: should be normalized
        if orography_encoding:
            if orography_ds is None:
                raise ValueError("orography_ds is required when orography_encoding=True")
            ds = orography_encoder(ds, orography_ds)

        # Climatological predictors: train-period statistics only.
        # An analysis climatology is the expected verifying state; the error
        # climatology is forecast-minus-analysis, matching the existing bias sign.
        if climatology_encoding or climatology_error_encoding:
            if fc_clim is None or an_clim is None:
                raise ValueError("Climatology encoding requires training climatologies")

            time_dim = ds.earthml.guessed_dims.time
            times = ds[time_dim].values
            analysis_clim = select_clim_for_time(an_clim, times, clim_period)
            forecast_clim = select_clim_for_time(fc_clim, times, clim_period)

            # For ensemble inputs, use mean forecast climatology; do not
            # accidentally introduce realization-dependent bias channels.
            realization_dim = forecast_clim.earthml.guessed_dims.realization
            if realization_dim is not None and realization_dim in forecast_clim.dims:
                forecast_clim = forecast_clim.mean(realization_dim, skipna=True)

            fc_name = forecast_target_var
            an_name = analysis_target_var
            extra = {}
            if climatology_encoding:
                extra[f"{an_name}_clim"] = analysis_clim[an_name]
            if climatology_error_encoding:
                extra[f"{fc_name}_error_clim"] = forecast_clim[fc_name] - analysis_clim[an_name]

            # temporal_offset=None prevents the temporal encoder from treating
            # climatology channels as historical forecast fields.
            for name, channel in extra.items():
                channel = channel.rename(name)
                channel.attrs = {
                    **channel.attrs,
                    "channel_normalize": True,
                    "channel_variable": fc_name,
                    "channel_temporal_offset": None,
                }
                extra[name] = channel
            ds = xr.merge([ds, xr.Dataset(extra)], compat="equals", join="exact")

        # Fixed encodings: deliberately left unnormalized
        if seasonal_encoding:
            ds = seasonal_cycle_encoder(
                ds,
                leadtime=leadtime,
                leadtime_unit=leadtime_unit,
            )

        if spatial_encoding:
            ds = spatial_position_encoder(ds)

        return ds

    fc_period_ds, an_period_ds = extract_period_from_ds(
        fc_ds=fc_ds,
        an_ds=an_ds,
        start=start,
        end=end,
        leadtime=leadtime,
        leadtime_unit=leadtime_unit,
        interpolate_analysis=interpolate_analysis,
        materialize=materialize,
    )

    if source_times_out is not None and source_split is not None:
        time_dim = fc_period_ds.earthml.guessed_dims.time
        source_times_out[source_split] = fc_period_ds[time_dim].values.copy()

    if fc_period_ds.sizes.get(fc_ds.earthml.guessed_dims.time, 0) == 0:
        raise ValueError(
            f"No forecast samples found for period {start} -> {end}, "
            f"leadtime={leadtime} {leadtime_unit.value}"
        )

    if an_period_ds.sizes.get(an_ds.earthml.guessed_dims.time, 0) == 0:
        raise ValueError(
            f"No analysis samples found for period {start} -> {end}, "
            f"leadtime={leadtime} {leadtime_unit.value}"
        )

    # Resolve target var
    if forecast_target_var is None:
        if len(fc_period_ds.data_vars) != 1:
            raise ValueError(
                "forecast_target_var is required for multivariable inputs"
            )
        forecast_target_var = next(iter(fc_period_ds.data_vars))

    if len(an_period_ds.data_vars) != 1:
        raise ValueError("Exactly one target variable is required")

    analysis_target_var = next(iter(an_period_ds.data_vars))

    if target_mode == "analysis":
        return _finish(_encode_input(fc_period_ds), an_period_ds)

    if target_mode == "residual":
        fc_base = fc_period_ds[forecast_target_var]

        if "realization" in fc_base.dims:
            fc_base = fc_base.mean("realization")

        target_ds = (
            an_period_ds[analysis_target_var] - fc_base
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_period_ds), target_ds)

    if target_mode == "residual_realization":
        target_ds = (
            an_period_ds[analysis_target_var]
            - fc_period_ds[forecast_target_var]
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_period_ds), target_ds)

    if fc_clim is None or an_clim is None:
        raise ValueError(
            f"Climatologies are required for target_mode={target_mode!r}"
        )

    # Anomaly target modes

    fc_clim_for_period = select_clim_for_time(
        fc_clim,
        fc_period_ds[fc_period_ds.earthml.guessed_dims.time].values,
        clim_period,
    )

    an_clim_for_period = select_clim_for_time(
        an_clim,
        an_period_ds[an_period_ds.earthml.guessed_dims.time].values,
        clim_period,
    )

    fc_clim_for_period = fc_clim_for_period.chunk(
        safe_chunk_spec(fc_clim_for_period, fc_clim)
    )
    an_clim_for_period = an_clim_for_period.chunk(
        safe_chunk_spec(an_clim_for_period, an_clim)
    )

    fc_anom = (fc_period_ds - fc_clim_for_period).unify_chunks()

    if fc_anom.sizes.get(fc_anom.earthml.guessed_dims.time, 0) == 0:
        raise ValueError(
            "Climatology alignment removed every time sample. "
            f"Period={start} -> {end}; "
            f"forecast times={fc_period_ds[fc_anom.earthml.guessed_dims.time].values[:3]}; "
            f"climatology dims={fc_clim.dims}"
        )

    an_anom = (an_period_ds - an_clim_for_period).unify_chunks()

    if target_mode == "anomaly":
        return _finish(_encode_input(fc_anom), an_anom)

    if target_mode == "anomaly_residual":
        fc_anom_base = fc_anom[forecast_target_var]

        if "realization" in fc_anom_base.dims:
            fc_anom_base = fc_anom_base.mean("realization")

        target_anom_ds = (
            an_anom[analysis_target_var] - fc_anom_base
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_anom), target_anom_ds)

    if target_mode == "anomaly_residual_realization":
        target_anom_ds = (
            an_anom[analysis_target_var]
            - fc_anom[forecast_target_var]
        ).to_dataset(name=analysis_target_var)

        return _finish(_encode_input(fc_anom), target_anom_ds)

    raise ValueError(f"Unsupported target_mode={target_mode!r}")


def make_init_month_dataset(
    x: xr.Dataset,
    y: xr.Dataset,
    month: int,
    *,
    dataset_kwargs: dict,
) -> XarrayDataset:
    x_time_dim = x.earthml.guessed_dims.time
    y_time_dim = y.earthml.guessed_dims.time

    if x_time_dim is None or y_time_dim is None:
        raise ValueError(
            "Could not determine input or target time dimension"
        )

    if x.sizes[x_time_dim] != y.sizes[y_time_dim]:
        raise ValueError(
            "Input and target have different sample counts: "
            f"{x.sizes[x_time_dim]} != {y.sizes[y_time_dim]}"
        )

    months = pd.DatetimeIndex(
        x[x_time_dim].values
    ).month.to_numpy()

    indices = np.flatnonzero(months == month)

    if indices.size == 0:
        raise ValueError(
            f"No samples found for initialization month {month}"
        )

    indexer: slice | np.ndarray = indices

    # Prefer a cheap regular slice whenever possible.
    if indices.size > 1:
        steps = np.diff(indices)

        if np.all(steps == steps[0]):
            step = int(steps[0])

            indexer = slice(
                int(indices[0]),
                int(indices[-1]) + step,
                step,
            )

    return XarrayDataset(
        x.isel({x_time_dim: indexer}),
        y.isel({y_time_dim: indexer}),
        **dataset_kwargs,
    )


def select_region(
    ds: xr.Dataset,
    region: dict[str, tuple[float, float]] | None,
) -> xr.Dataset:
    if region is None:
        return ds

    indexers = {}

    lat = region.get("lat")
    lon = region.get("lon")

    if lat is not None:
        indexers["latitude"] = slice(*lat)
    if lon is not None:
        indexers["longitude"] = slice(*lon)

    return ds.sel(indexers) if indexers else ds


def select_region_pair(
    pair: XarrayPair,
    region: dict[str, tuple[float, float]] | None,
) -> XarrayPair:
    return {
        "x": select_region(pair["x"], region),
        "y": select_region(pair["y"], region),
    }


def make_region_dataset(
    x: xr.Dataset,
    y: xr.Dataset,
    region: dict[str, tuple[float, float]] | None,
    *,
    dataset_kwargs: dict,
) -> XarrayDataset:
    return XarrayDataset(
        select_region(x, region),
        select_region(y, region),
        **dataset_kwargs,
    )


def make_train_test_datasets_for_leadtime(
    forecast_ds_path: str | Path | Sequence[str | Path],
    analysis_ds_path: str | Path,
    leadtime: int | float,
    leadtime_unit: LeadtimeUnit,
    train_start: str,
    train_end: str,
    val_start: str | None,
    val_end: str | None,
    test_start: str,
    test_end: str,
    target_mode: TargetMode = "analysis",
    clim_period: ClimPeriod = ClimPeriod.MONTH,
    forecast_vars: Sequence[str] | None = None,
    analysis_vars: Sequence[str] | None = None,
    region: dict | None = None,
    dataset_kwargs: dict | None = None,
    temporal_evolution_encoding: tuple[int, ...] = (),
    climatology_encoding: bool = False,
    climatology_error_encoding: bool = False,
    seasonal_encoding: bool = False,
    ensemble_encoding: bool = False,
    spatial_encoding: bool = False,
    orography_encoding: bool = False,
    orography_ds: xr.Dataset | None = None,
    input_realization_avg: bool = False,
    interpolate_analysis: bool = True,
    materialize: bool = False,
    separate_training_by_init_period: ClimPeriod | None = None,
    defer_dataset_creation: bool = False,
) -> LeadtimeDatasets:
    logger = get_logger()
    source_initialization_times: dict[str, np.ndarray] = {}

    dataset_kwargs = dataset_kwargs or {}

    lon = region["lon"] if region is not None else None
    lat = region["lat"] if region is not None else None

    forecast_paths = (
        [forecast_ds_path]
        if isinstance(forecast_ds_path, (str, Path))
        else list(forecast_ds_path)
    )

    if not forecast_paths:
        raise ValueError("forecast_ds_path cannot be empty")

    forecast_datasets = [
        open_zarr(path)
        for path in forecast_paths
    ]

    fc_ds = (
        forecast_datasets[0]
        if len(forecast_datasets) == 1
        else xr.merge(
            forecast_datasets,
            compat="equals",
            join="exact",
        )
    )

    an_ds = open_zarr(analysis_ds_path)

    if forecast_vars is not None:
        fc_ds = fc_ds[list(forecast_vars)]

    if analysis_vars is not None:
        an_ds = an_ds[list(analysis_vars)]

    if forecast_vars is None:
        if len(fc_ds.data_vars) != 1:
            raise ValueError(
                "forecast_vars is required for multivariable forecasts"
            )
        forecast_target_var = next(iter(fc_ds.data_vars))
    else:
        if not forecast_vars:
            raise ValueError("forecast_vars cannot be empty")
        forecast_target_var = forecast_vars[0]

    # Select region
    if lat is not None:
        fc_ds = fc_ds.sel(latitude=slice(*lat))
        an_ds = an_ds.sel(latitude=slice(*lat))
    if lon is not None:
        fc_ds = fc_ds.sel(longitude=slice(*lon))
        an_ds = an_ds.sel(longitude=slice(*lon))

    if (
        target_mode in {"anomaly", "anomaly_residual", "anomaly_residual_realization"}
        or climatology_encoding
        or climatology_error_encoding
    ):
        fc_clim_ds, an_clim_ds = extract_period_from_ds(
            fc_ds=fc_ds,
            an_ds=an_ds,
            start=train_start,
            end=train_end,
            leadtime=leadtime,
            leadtime_unit=leadtime_unit,
            interpolate_analysis=interpolate_analysis,
        )

        fc_time_dim = fc_ds.earthml.guessed_dims.time
        an_time_dim = an_ds.earthml.guessed_dims.time

        fc_clim = calculate_climatology(fc_clim_ds, fc_time_dim, clim_period)
        an_clim = calculate_climatology(an_clim_ds, an_time_dim, clim_period)

    else:
        fc_clim = None
        an_clim = None

    x_train, y_train = make_leadtime_pair(
        fc_ds=fc_ds,
        an_ds=an_ds,
        leadtime=leadtime,
        leadtime_unit=leadtime_unit,
        start=train_start,
        end=train_end,
        fc_clim=fc_clim,
        an_clim=an_clim,
        forecast_target_var=forecast_target_var,
        target_mode=target_mode,
        clim_period=clim_period,
        temporal_evolution_encoding=temporal_evolution_encoding,
        climatology_encoding=climatology_encoding,
        climatology_error_encoding=climatology_error_encoding,
        source_times_out=source_initialization_times,
        source_split="train",
        seasonal_encoding=seasonal_encoding,
        ensemble_encoding=ensemble_encoding,
        spatial_encoding=spatial_encoding,
        orography_encoding=orography_encoding,
        orography_ds=orography_ds,
        input_realization_avg=input_realization_avg,
        interpolate_analysis=interpolate_analysis,
        materialize=materialize,
    )

    x_train, y_train = drop_zero_valid_target_samples(
        x_train,
        y_train,
        label="train",
    )

    val_ds: XarrayDataset | XarrayPair | None = None
    if val_start is not None and val_end is not None:
        x_val, y_val = make_leadtime_pair(
            fc_ds=fc_ds,
            an_ds=an_ds,
            leadtime=leadtime,
            leadtime_unit=leadtime_unit,
            start=val_start,
            end=val_end,
            fc_clim=fc_clim,
            an_clim=an_clim,
            forecast_target_var=forecast_target_var,
            target_mode=target_mode,
            clim_period=clim_period,
            temporal_evolution_encoding=temporal_evolution_encoding,
            climatology_encoding=climatology_encoding,
            climatology_error_encoding=climatology_error_encoding,
            source_times_out=source_initialization_times,
            source_split="val",
            seasonal_encoding=seasonal_encoding,
            ensemble_encoding=ensemble_encoding,
            spatial_encoding=spatial_encoding,
            orography_encoding=orography_encoding,
            orography_ds=orography_ds,
            input_realization_avg=input_realization_avg,
            interpolate_analysis=interpolate_analysis,
            materialize=materialize,
        )

        x_val, y_val = drop_zero_valid_target_samples(
            x_val,
            y_val,
            label="validation",
        )

        if defer_dataset_creation or separate_training_by_init_period is not None:
            val_ds = {
                "x": x_val,
                "y": y_val,
            }
        else:
            val_ds = XarrayDataset(
                x_val,
                y_val,
                **dataset_kwargs,
            )

    x_test, y_test = make_leadtime_pair(
        fc_ds=fc_ds,
        an_ds=an_ds,
        leadtime=leadtime,
        leadtime_unit=leadtime_unit,
        start=test_start,
        end=test_end,
        fc_clim=fc_clim,
        an_clim=an_clim,
        forecast_target_var=forecast_target_var,
        target_mode=target_mode,
        clim_period=clim_period,
        temporal_evolution_encoding=temporal_evolution_encoding,
        climatology_encoding=climatology_encoding,
        climatology_error_encoding=climatology_error_encoding,
        source_times_out=source_initialization_times,
        source_split="test",
        seasonal_encoding=seasonal_encoding,
        ensemble_encoding=ensemble_encoding,
        spatial_encoding=spatial_encoding,
        orography_encoding=orography_encoding,
        orography_ds=orography_ds,
        input_realization_avg=input_realization_avg,
        interpolate_analysis=interpolate_analysis,
        materialize=materialize,
    )

    x_test, y_test = drop_zero_valid_target_samples(
        x_test,
        y_test,
        label="test",
    )

    if defer_dataset_creation or separate_training_by_init_period is not None:
        train_ds = {
            "x": x_train,
            "y": y_train,
        }

        test_ds = {
            "x": x_test,
            "y": y_test,
        }
    else:
        train_ds = XarrayDataset(
            x_train,
            y_train,
            **dataset_kwargs,
        )

        test_ds = XarrayDataset(
            x_test,
            y_test,
            **dataset_kwargs,
        )

    return {
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "x_clim": fc_clim,
        "y_clim": an_clim,
        "source_initialization_times": source_initialization_times,
    }


def drop_zero_valid_target_samples(
    x_ds: xr.Dataset,
    y_ds: xr.Dataset,
    *,
    time_dim: str | None = None,
    label: str = "dataset",
) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Remove time samples for which every target value is non-finite.

    A sample is retained when at least one target variable contains at least
    one finite value across all non-time dimensions.
    """
    logger = get_logger()

    if time_dim is None:
        time_dim = y_ds.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(f"{label}: could not determine target time dimension")

    if time_dim not in y_ds.dims:
        raise ValueError(
            f"{label}: time dimension {time_dim!r} is not present in target"
        )

    valid_by_variable: list[xr.DataArray] = []

    for name, da in y_ds.data_vars.items():
        if time_dim not in da.dims:
            continue

        reduce_dims = tuple(dim for dim in da.dims if dim != time_dim)

        finite = np.isfinite(da)

        if reduce_dims:
            finite = finite.any(dim=reduce_dims)

        valid_by_variable.append(finite)

    if not valid_by_variable:
        raise ValueError(
            f"{label}: no target variables contain time dimension {time_dim!r}"
        )

    valid_sample = valid_by_variable[0]
    for valid in valid_by_variable[1:]:
        valid_sample = valid_sample | valid

    # This is only a one-dimensional boolean vector over time.
    valid_sample = valid_sample.compute()

    keep_indices = np.flatnonzero(valid_sample.values)
    dropped_indices = np.flatnonzero(~valid_sample.values)

    if dropped_indices.size:
        dropped_times = y_ds[time_dim].values[dropped_indices]

        logger.print(
            f"{label}: dropping {dropped_indices.size} "
            f"zero-valid target samples out of "
            f"{y_ds.sizes[time_dim]}",
            level=logging.WARNING,
        )

        for index, timestamp in zip(
            dropped_indices,
            dropped_times,
            strict=False,
        ):
            logger.print(
                f"[yellow]  index={index}, time={timestamp}[/yellow]"
            )

    if keep_indices.size == 0:
        raise ValueError(
            f"{label}: every target sample has zero valid elements"
        )

    x_ds = x_ds.isel({time_dim: keep_indices})
    y_ds = y_ds.isel({time_dim: keep_indices})

    x_ds, y_ds = xr.align(
        x_ds,
        y_ds,
        join="exact",
    )

    return x_ds, y_ds


def resolve_accelerator_and_device() -> tuple[str, torch.device]:
    if torch.cuda.is_available():
        return "gpu", torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.device("mps")
    return "cpu", torch.device("cpu")


def init_callbacks(
    ckpt_folder_path: str | Path,
    weights_folder_path: str | Path,
    patience: int,
    suffix: str = "",
):
    # Initialize trainer callbacks
    callbacks = []

    # Early stopping
    callbacks.append(
        RichEarlyStopping(
            monitor="val_loss",
            patience=patience,
            verbose=True,
            mode="min",
        )
    )

    # Checkpointing every N epochs
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_folder_path,
        every_n_epochs=1,
        save_last=True,
        save_top_k=1,
        filename=f"checkpoint{suffix}",
        enable_version_counter=False,
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = f"last{suffix}"
    callbacks.append(checkpoint_callback)

    # Model best weights, MUST be the last ModelCheckpoint. Can append from here since ModelCheckpoint will always be the last callbacks
    callbacks.append(
        ModelCheckpoint(
            dirpath=weights_folder_path,
            monitor="val_loss",
            save_top_k=1,
            mode="min",
            filename=f"weights{suffix}",
            enable_version_counter=False,
        )
    )

    callbacks.append(
        LearningRateChangePrinter()
    )

    callbacks.append(
        RichProgressBar()
    )

    return callbacks

# ==========================================================
# Save utils
# ==========================================================

def _infer_RT_from_source(dataset: XarrayDataset) -> tuple[int, int]:
    target_ds = dataset.target_ds

    tdim = target_ds.earthml.guessed_dims.time or "time"
    T_out = int(target_ds.sizes.get(tdim, 1))

    # If target was deterministic/averaged, model output has no ensemble sample axis.
    if getattr(dataset, "realization_as_channel", False):
        if getattr(dataset, "output_realizations", "deterministic") == "ensemble":
            input_ds = dataset.input_ds
            rdim = "realization"
            R_out = int(input_ds.sizes.get(rdim, 1))
        else:
            R_out = 1
    else:
        input_ds = dataset.input_ds
        rdim = "realization"
        R_out = int(input_ds.sizes.get(rdim, 1))

        # If the target is deterministic and repeated across input R, old path needs R_out.
        # Keep this for realization_as_channel=False.
        if getattr(dataset, "target_realization_avg", True):
            R_out = R_out

    return R_out, T_out

def _reconstruct_pred_tensor(
    data: torch.Tensor,     # (N,C,H,W)
    meta_ds: xr.Dataset,    # for slicing/copying coords/attrs
    R_out: int,
    T_out: int,
    realization_as_channel: bool = False,
    rdim: str = "realization",
    tdim: str = "time",
    ydim: str = "latitude",
    xdim: str = "longitude",
) -> tuple[torch.Tensor, xr.Dataset]:
    """
    Canonical output ALWAYS (C, R_out, T_out, H, W).
    If output is deterministic, ensures R_out==1 and adds singleton realization dim.
    """
    if data.ndim != 4:
        raise ValueError(f"Expected preds as (N,C,H,W), got {tuple(data.shape)}")

    # (C,N,H,W)
    x = data.permute(1, 0, 2, 3).contiguous()
    C_model, N, H, W = x.shape

    if realization_as_channel:
        # Here N should be time
        if N != T_out:
            raise ValueError(f"realization_as_channel=True expects N==T ({N} != {T_out})")

        if R_out == 1:
            x = x.unsqueeze(1)  # (C,1,T,H,W)
        else:
            # channels contain realizations: C_model == C * R_out
            if C_model % R_out != 0:
                raise ValueError(f"C_model={C_model} not divisible by R_out={R_out}")
            C = C_model // R_out
            # Inverse of dataset packing:
            # (C, T, R, H, W) -> transpose(0, 2, 1, 3, 4) -> (C*R, T, H, W)
            x = x.unflatten(0, (C, R_out)).contiguous()

    else:
        # Here realizations are flattened into N if R_out>1, else N is time
        if R_out == 1:
            if N != T_out:
                raise ValueError(f"deterministic expects N==T ({N} != {T_out})")
            x = x.unsqueeze(1)  # (C,1,T,H,W)
        else:
            if N != T_out * R_out:
                raise ValueError(f"ensemble expects N==T*R ({N} != {T_out*R_out})")
            # time-major flatten (t slow, r fast): (C,N,H,W)->(C,T,R,H,W)->(C,R,T,H,W)
            x = x.unflatten(1, (T_out, R_out)).permute(0, 2, 1, 3, 4).contiguous()

    indexers: dict[str, slice] = {}
    if rdim in meta_ds.dims:
        indexers[rdim] = slice(0, R_out)
    if tdim in meta_ds.dims:
        indexers[tdim] = slice(0, T_out)
    if ydim in meta_ds.dims:
        indexers[ydim] = slice(0, H)
    if xdim in meta_ds.dims:
        indexers[xdim] = slice(0, W)
    if indexers:
        meta_ds = meta_ds.isel(indexers)

    return x, meta_ds


def convert_to_xarray(
    data: torch.Tensor,
    dataset: XarrayDataset,
    var_list: Sequence,
):
    # Predictions live on the target grid, so keep target metadata/coords.
    meta_ds = dataset.target_ds

    R_source, T_out = _infer_RT_from_source(dataset)

    # print(f"R_source={R_source}, T_out={T_out}")

    channel_representation = getattr(
        dataset,
        "channel_representation",
        None,
    )

    R_out = R_source
    realization_as_channel = (channel_representation == "realization")

    input_ds = dataset.input_ds
    target_rdim = meta_ds.earthml.guessed_dims.realization
    input_rdim = input_ds.earthml.guessed_dims.realization
    rdim = target_rdim or input_rdim or "realization"
    tdim = meta_ds.earthml.guessed_dims.time or "time"
    ydim = meta_ds.earthml.guessed_dims.latitude or "latitude"
    xdim = meta_ds.earthml.guessed_dims.longitude or "longitude"

    allowed_dims = {tdim, ydim, xdim, rdim, "missed_time"}
    meta_ds = meta_ds.earthml.remove_dims_and_coords(allowed_dims)
    base_order = [rdim, tdim, ydim, xdim]
    order = [d for d in base_order if d in meta_ds.dims]
    order += [d for d in meta_ds.dims if d not in order]
    meta_ds = meta_ds.transpose(*order, missing_dims="ignore")

    input_has_matching_r = (
        input_rdim is not None
        and input_rdim in input_ds.dims
        and int(input_ds.sizes[input_rdim]) == R_out
    )

    # Ensemble predictions should follow the input realization convention
    # when the target metadata is deterministic/singleton.
    if (
        R_out > 1
        and rdim is not None
        and (
            rdim not in meta_ds.dims
            or int(meta_ds.sizes.get(rdim, 1)) != R_out
        )
    ):
        if not input_has_matching_r:
            raise ValueError(
                "Cannot reconstruct ensemble prediction coordinates: "
                f"target realization dim '{rdim}' has size "
                f"{meta_ds.sizes.get(rdim, 'missing')} but expected {R_out}, "
                f"and input realization dim '{input_rdim}' is unavailable."
            )

        if rdim in meta_ds.dims:
            meta_ds = meta_ds.drop_dims(rdim)

        input_rcoord = input_ds.coords.get(input_rdim)
        if input_rcoord is not None:
            if input_rdim != rdim:
                input_rcoord = input_rcoord.rename({input_rdim: rdim})
            meta_ds = meta_ds.assign_coords({rdim: input_rcoord})
        else:
            meta_ds = meta_ds.assign_coords({rdim: np.arange(R_out, dtype=np.int64)})

        base_order = [rdim, tdim, ydim, xdim]
        order = [d for d in base_order if d in meta_ds.dims]
        order += [d for d in meta_ds.dims if d not in order]
        meta_ds = meta_ds.transpose(*order, missing_dims="ignore")

    data_vars, meta_ds = _reconstruct_pred_tensor(
        data,
        meta_ds,
        R_out=R_out,
        T_out=T_out,
        realization_as_channel=realization_as_channel,
        rdim=rdim,
        tdim=tdim,
        ydim=ydim,
        xdim=xdim,
    )

    # Use meta dim names if present; otherwise drop them safely.
    dims = []
    if rdim in meta_ds.dims:
        dims.append(rdim)
    dims += [d for d in (tdim, ydim, xdim) if d in meta_ds.dims]

    # If metadata lacks realization dim, write deterministic view
    if rdim not in meta_ds.dims:
        data_vars = data_vars.squeeze(1)  # (C,T,H,W)

    pred_ds_raw = xr.Dataset(
        {
            var: (dims, data_vars[i].cpu().numpy())
            for i, var in enumerate(var_list)
        },
        coords={c: meta_ds.coords[c] for c in meta_ds.coords},
        attrs=meta_ds.attrs,
    )

    return pred_ds_raw


def save_normalized_fields(
    dataset: XarrayDataset,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    baseline: torch.Tensor,
    filepath: Path,
    baseline_zero_correction: torch.Tensor | None = None,
) -> None:
    """Save normalized NN tensors with time, channel and spatial coordinates."""

    if inputs.ndim != 4 or targets.ndim != 4 or predictions.ndim != 4:
        raise ValueError("Expected normalized tensors with shape (N,C,H,W)")

    if targets.shape != predictions.shape:
        raise ValueError("Target/prediction shape mismatch")

    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("Input/target sample count mismatch")

    if baseline.shape != targets.shape:
        raise ValueError(f"Baseline/target shape mismatch: {baseline.shape} != {targets.shape}")

    if (
        baseline_zero_correction is not None
        and baseline_zero_correction.shape != targets.shape
    ):
        raise ValueError("Zero-correction baseline/target shape mismatch")

    ref_ds = dataset.input_ds

    time_dim = ref_ds.earthml.guessed_dims.time
    lat_dim = ref_ds.earthml.guessed_dims.latitude
    lon_dim = ref_ds.earthml.guessed_dims.longitude

    if time_dim is None or lat_dim is None or lon_dim is None:
        raise ValueError("Cannot determine input dataset dimensions")

    times = np.asarray(ref_ds[time_dim].values)
    n_times = len(times)
    n_samples_per_init = dataset.samples_per_init

    if inputs.shape[0] != n_times * n_samples_per_init:
        raise ValueError(
            "Cannot reshape normalized tensors into initialization times: "
            f"{inputs.shape[0]} != {n_times} * {n_samples_per_init}"
        )

    if inputs.shape[-2:] != (
        len(ref_ds[lat_dim]),
        len(ref_ds[lon_dim]),
    ):
        raise ValueError("Input grid does not match dataset coordinates")

    if targets.shape[-2:] != inputs.shape[-2:]:
        raise ValueError("Input and target grids differ")

    def reshape(tensor: torch.Tensor) -> np.ndarray:
        values = tensor.detach().float().cpu().numpy()
        return values.reshape(
            n_times,
            n_samples_per_init,
            values.shape[1],
            values.shape[2],
            values.shape[3],
        )

    dims = (
        time_dim,
        "sample_within_init",
        "input_channel",
        lat_dim,
        lon_dim,
    )

    target_dims = (
        time_dim,
        "sample_within_init",
        "target_channel",
        lat_dim,
        lon_dim,
    )

    ds = xr.Dataset(
        data_vars={
            "input": (dims, reshape(inputs)),
            "target": (target_dims, reshape(targets)),
            "prediction": (target_dims, reshape(predictions)),
            "baseline": (target_dims, reshape(baseline)),
        },
        coords={
            time_dim: times,
            "sample_within_init": np.arange(n_samples_per_init),
            "input_channel": np.arange(inputs.shape[1]),
            "target_channel": np.arange(targets.shape[1]),
            lat_dim: ref_ds[lat_dim].values,
            lon_dim: ref_ds[lon_dim].values,
        },
        attrs={
            "description": "Normalized NN input, target, prediction and original-forecast baseline",
        },
    )

    if baseline_zero_correction is not None:
        ds["baseline_zero_correction"] = (
            target_dims,
            reshape(baseline_zero_correction),
        )

    if n_samples_per_init == 1:
        ds = ds.isel(sample_within_init=0, drop=True)

    ds = ds.chunk(
        safe_chunk_spec(ds, ref_ds)
    ).unify_chunks()

    save_zarr(
        ds,
        filepath,
        safe_chunk_spec(ds, ref_ds),
    )


def print_training_recap(
    *,
    s: Settings,
    datamodule: SplitDataModule,
    test_dataset: XarrayDataset,
    net_kwargs: dict,
    exp_ratio: tuple[int, int],
    region_name: str,
    accelerator: str,
    device: torch.device,
    leadtime: int | float | str,
    normalization_name: str,
    normalize_input: Normalize,
    dry_run: bool,
    force_retrain: bool,
    force_test: bool,
    interpolate_analysis: bool,
    exp_name: str | None = None,
    weights_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    source_initialization_times: Mapping[str, Sequence] | None = None,
    member: NeuralMember | None = None,
) -> None:
    train_dataset = datamodule.train_dataset
    val_dataset = datamodule.val_dataset

    source_train_dataset = datamodule.source_dataset
    source_val_dataset = datamodule.explicit_val_dataset

    train_idx = datamodule.train_indices
    val_idx = datamodule.val_indices

    n_train_batches = len(datamodule.train_dataloader())
    optimizer_steps_per_epoch = int(
        np.ceil(n_train_batches / s.accumulate_grad_batches)
    )

    logger = get_logger()

    # ----------------------------------------------------------
    # Initialization-time diagnostics
    # ----------------------------------------------------------

    def get_initialization_times(
        dataset: XarrayDataset | None,
    ) -> pd.DatetimeIndex:
        if dataset is None:
            return pd.DatetimeIndex([])

        time_dim = dataset.input_ds.earthml.guessed_dims.time

        return pd.DatetimeIndex(
            dataset.input_ds[time_dim].values
        ).sort_values().unique()

    def get_initialization_summary(
        dataset: XarrayDataset | None,
        original_times: Sequence | None,
    ) -> dict:
        if dataset is None:
            return {}

        retained = get_initialization_times(dataset)

        summary = {
            "retained": len(retained),
            "first": str(retained[0]) if len(retained) else None,
            "last": str(retained[-1]) if len(retained) else None,
            "frequency": None,
            "source_count": None,
            "source_missing_count": None,
            "source_missing_times": None,
            "excluded_count": None,
            "excluded_times": None,
        }

        if original_times is None:
            return summary

        original = pd.DatetimeIndex(
            original_times
        ).sort_values().unique()

        if original.empty:
            return summary

        # Infer from pre-encoding timestamps, not retained samples.
        frequency = infer_initialization_frequency_from_times(original)

        # Original timestamps that were dropped by temporal encoding
        # and/or subsequent preprocessing.
        excluded = original.difference(retained)

        summary.update({
            "frequency": str(frequency) if frequency is not None else None,
            "source_count": len(original),
            "excluded_count": len(excluded),
            "excluded_times": tuple(str(t) for t in excluded),
        })

        if frequency is not None:
            expected = pd.date_range(
                start=original[0],
                end=original[-1],
                freq=frequency,
            )

            source_missing = expected.difference(original)

            summary.update({
                "source_missing_count": len(source_missing),
                "source_missing_times": tuple(
                    str(t) for t in source_missing
                ),
            })

        return summary

    # Use the full source datasets for the retained timeline,
    # rather than potentially subsampled training/validation views.
    original = source_initialization_times or {}

    train_init = get_initialization_summary(
        source_train_dataset,
        original.get("train"),
    )

    val_init = get_initialization_summary(
        source_val_dataset,
        original.get("val"),
    )

    test_init = get_initialization_summary(
        test_dataset,
        original.get("test"),
    )

    # ----------------------------------------------------------
    # Training recap
    # ----------------------------------------------------------

    flat_recap = {
        "experiment.number": f"{exp_ratio[0]} / {exp_ratio[1]}",
        "experiment.name": exp_name or s.output_name,
        "experiment.leadtime": f"{leadtime} {s.leadtime_unit.value}",
        "experiment.seed": member[0] if member is not None else s.seed,
        "experiment.neural_repeat": member[1] if member is not None else None,
        "experiment.neural_member": (
            f"{s.neural_members.index(member) + 1} / {len(s.neural_members)}"
            if member is not None
            else None
        ),
        "experiment.neural_ensemble_size": (
            len(s.neural_members) if s.neural_ensemble else None
        ),
        "experiment.separate_training_by_init_period": s.separate_training_by_init_period,

        "run.dry_run": dry_run,
        "run.force_retrain": force_retrain,
        "run.force_test": force_test,

        "preprocessing.interpolate_analysis": interpolate_analysis,

        "source.forecast": f"{s.model_fc}/{s.var_fc}",
        "source.analysis": f"{s.model_an}/{s.var_an}",

        "domain.reqested_region": f"{s.region_name} {s.region}",
        "domain.regional_training": s.regional_training,
        "domain.regional_size": (
            f"{region_name}: "
            f"lat={s.regional_training_lat_size} "
            f"x lon={s.regional_training_lon_size}"
            if s.regional_training else None
        ),
        "domain.grid_shape": tuple(train_dataset.x.shape[-2:]),

        "period.train": (
            f"{s.train_start} → {s.train_end} "
            f"({source_train_dataset.n_init_times} retained initializations)"
        ),
        "period.val": (
            f"{s.val_start} → {s.val_end} "
            f"({source_val_dataset.n_init_times} retained initializations)"
            if source_val_dataset is not None else None
        ),
        "period.test": (
            f"{s.test_start} → {s.test_end} "
            f"({test_dataset.n_init_times} retained initializations)"
        ),

        "period.train_frequency": train_init.get("frequency"),
        "period.train_source_initializations": train_init.get("source_count"),
        "period.train_retained_initializations": train_init.get("retained"),
        "period.train_source_missing_count": train_init.get("source_missing_count"),
        "period.train_source_missing_times": train_init.get("source_missing_times"),
        "period.train_excluded_count": train_init.get("excluded_count"),
        "period.train_excluded_times": train_init.get("excluded_times"),
        "period.train_first_initialization": train_init.get("first"),
        "period.train_last_initialization": train_init.get("last"),

        "period.val_frequency": val_init.get("frequency"),
        "period.val_source_initializations": val_init.get("source_count"),
        "period.val_retained_initializations": val_init.get("retained"),
        "period.val_source_missing_count": val_init.get("source_missing_count"),
        "period.val_source_missing_times": val_init.get("source_missing_times"),
        "period.val_excluded_count": val_init.get("excluded_count"),
        "period.val_excluded_times": val_init.get("excluded_times"),
        "period.val_first_initialization": val_init.get("first"),
        "period.val_last_initialization": val_init.get("last"),

        "period.test_frequency": test_init.get("frequency"),
        "period.test_source_initializations": test_init.get("source_count"),
        "period.test_retained_initializations": test_init.get("retained"),
        "period.test_source_missing_count": test_init.get("source_missing_count"),
        "period.test_source_missing_times": test_init.get("source_missing_times"),
        "period.test_excluded_count": test_init.get("excluded_count"),
        "period.test_excluded_times": test_init.get("excluded_times"),
        "period.test_first_initialization": test_init.get("first"),
        "period.test_last_initialization": test_init.get("last"),

        "dataset.train_available_samples": len(source_train_dataset),
        "dataset.val_available_samples": (
            len(source_val_dataset)
            if source_val_dataset is not None else None
        ),
        "dataset.test_available_samples": len(test_dataset),
        "dataset.samples_per_init": train_dataset.samples_per_init,
        "dataset.train_x": tuple(train_dataset.x.shape),
        "dataset.train_y": tuple(train_dataset.y.shape),
        "dataset.val_x": (
            tuple(val_dataset.x.shape)
            if val_dataset is not None else None
        ),
        "dataset.val_y": (
            tuple(val_dataset.y.shape)
            if val_dataset is not None else None
        ),
        "dataset.test_x": tuple(test_dataset.x.shape),
        "dataset.test_y": tuple(test_dataset.y.shape),

        "target.mode": s.target_mode,
        "target.clim_period": s.clim_period,
        "target.lead_period_offset": s.lead_period_offset,
        "target.torch_mask": s.torch_mask,
        "target.fill_nan_value": s.fill_nan_value,

        "ensemble.input_realization_avg": s.input_realization_avg,
        "ensemble.target_realization_avg": s.target_realization_avg,
        "ensemble.output_realizations": s.output_realizations,

        "split.strategy": s.split_strategy,
        "split.train_fraction": (
            s.train_fraction
            if s.split_strategy != "explicit" else None
        ),
        "split.train_initializations_requested": s.train_subsamples,
        "split.val_initializations_requested": s.val_subsamples,
        "split.train_samples": len(train_dataset),
        "split.val_samples": (
            len(val_dataset) if val_dataset is not None else None
        ),
        "split.train_sample_idx_span": (
            f"{train_idx[0]} → {train_idx[-1]}"
            if train_idx is not None and len(train_idx) > 0
            else None
        ),
        "split.val_sample_idx_span": (
            f"{val_idx[0]} → {val_idx[-1]}"
            if val_idx is not None and len(val_idx) > 0
            else None
        ),
        "split.shuffle_train_batch": datamodule.shuffle_train,
        "split.group_batches_by_month": datamodule.group_batches_by_month,
        "split.drop_last_train": datamodule.drop_last_train,

        "model.network": s.net_name,
        "model.net_kwargs": net_kwargs,
        "model.loss": s.loss_name,
        "model.loss_kwargs": s.loss_kwargs,
        "model.channel_representation": s.channel_representation,
        "model.init_period_dim": (
            s.init_period_dim
            if s.channel_representation == "init_period" else None
        ),
        "model.norm_layer": s.training_norm,
        "model.input_channels": tuple(
            (
                channel.name,
                channel.variable,
                channel.temporal_offset,
                channel.normalize,
            )
            for channel in train_dataset.tensor_input_channels
        ),
        "model.target_channels": tuple(
            channel.name
            for channel in train_dataset.target_channels
        ),
        "model.target_to_input_indices": (
            train_dataset.target_to_input_channel_indices()
        ),

        "training.torch_workers": s.torch_workers,
        "training.normalization": (
            f"{normalization_name}(x), {normalization_name}(y)"
        ),
        "training.normalization_input_mean": s.normalization_input_mean,
        "training.normalization_input_std": s.normalization_input_std,
        "training.normalization_target_mean": s.normalization_target_mean,
        "training.normalization_target_std": s.normalization_target_std,
        "training.normalization_fit_initializations": train_dataset.n_init_times,
        "training.normalization_fit_samples": len(train_dataset),
        "training.normalize_input_channels": tuple(
            train_dataset.tensor_input_channels[i].name
            for i in normalize_input.included_channels
        ),

        "training.sample_target_mean": s.sample_target_mean,
        "training.sample_target_std": s.sample_target_std,
        "training.climatology_encoding": s.climatology_encoding,
        "training.climatology_error_encoding": s.climatology_error_encoding,
        "training.temporal_evolution_encoding": s.temporal_evolution_encoding,
        "training.seasonal_encoding": (
            s.seasonal_encoding
            and s.channel_representation != "init_period"
        ),
        "training.ensemble_encoding": s.ensemble_encoding,
        "training.spatial_encoding": s.spatial_encoding,
        "training.orography_encoding": s.orography_encoding,

        "training.learning_rate": s.init_learning_rate,
        "training.weight_decay": s.weight_decay,
        "training.batch_size": s.batch_size,
        "training.accumulate_grad_batches": s.accumulate_grad_batches,
        "training.effective_batch_size": (
            s.batch_size * s.accumulate_grad_batches
        ),
        "training.train_batches_per_epoch": n_train_batches,
        "training.optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "training.max_epochs": s.max_epochs,
        "training.patience": s.early_stopping_patience,
        "training.precision": s.trainer_precision,
        "training.accelerator": f"{accelerator} ({device})",

        "paths.weights_dir": weights_dir,
        "paths.checkpoints_dir": checkpoints_dir,
    }

    table = Table(
        flat_recap,
        title="Training recap",
        twocols=True,
    ).table

    log_renderable(
        table,
        logger=logger,
    )


def _combine_predictions(
    s: Settings,
    data_type: Literal["train", "val", "test"],
    pred_records: list[PredictionRecord],
    output_suffix: str = "corrected",
) -> None:
    if not pred_records:
        return

    logger = get_logger()

    records_by_leadtime: dict[
        int,
        list[tuple[str | None, str, NeuralMember | None, Path]],
    ] = {}

    for leadtime, init_period, regional_name, member, path in pred_records:
        records_by_leadtime.setdefault(
            leadtime,
            [],
        ).append(
            (init_period, regional_name, member, path)
        )

    leadtime_datasets: list[xr.Dataset] = []
    for leadtime in sorted(records_by_leadtime):
        records_for_leadtime = records_by_leadtime[leadtime]

        records_by_init_period: dict[
            str | None,
            list[tuple[str, NeuralMember | None, Path]],
        ] = {}

        for init_period, regional_name, member, path in records_for_leadtime:
            records_by_init_period.setdefault(
                init_period,
                [],
            ).append(
                (regional_name, member, path)
            )

        init_period_datasets: list[xr.Dataset] = []

        for init_period in sorted(
            records_by_init_period,
            key=lambda value: (
                int(value) if value is not None else 0
            ),
        ):
            regional_records = records_by_init_period[init_period]

            regional_datasets: list[xr.Dataset] = []
            records_by_region: dict[
                str,
                list[tuple[NeuralMember | None, Path]],
            ] = {}

            for regional_name, member, path in regional_records:
                records_by_region.setdefault(
                    regional_name,
                    [],
                ).append((member, path))

            for regional_name in sorted(records_by_region):

                member_records = records_by_region[regional_name]

                member_datasets = []
                member_seeds = []
                member_repeats = []

                for member, path in sorted(
                    member_records,
                    key=lambda item: (
                        item[0] if item[0] is not None else (-1, -1)
                    ),
                ):
                    if not path.exists():
                        raise FileNotFoundError(
                            f"Missing {data_type} prediction store for "
                            f"leadtime={leadtime}, "
                            f"init_period={init_period}, "
                            f"region={regional_name}, "
                            f"member={member}: {path}"
                        )

                    member_datasets.append(open_zarr(path))

                    if member is not None:
                        member_seeds.append(member[0])
                        member_repeats.append(member[1])

                if s.neural_ensemble:
                    combined_members = xr.concat(
                        member_datasets,
                        dim=xr.IndexVariable(
                            "neural_member",
                            np.arange(len(member_datasets)),
                        ),
                        coords="minimal",
                        compat="equals",
                        join="exact",
                    )

                    combined_members = combined_members.assign_coords(
                        neural_seed=(
                            "neural_member",
                            member_seeds,
                        ),
                        neural_repeat=(
                            "neural_member",
                            member_repeats,
                        ),
                    )

                else:
                    if len(member_datasets) != 1:
                        raise ValueError(
                            "Expected exactly one prediction dataset "
                            "when neural ensemble mode is disabled."
                        )

                    combined_members = member_datasets[0]

                regional_datasets.append(combined_members)

            if len(regional_datasets) == 1:
                combined_regions = regional_datasets[0]
            else:
                combined_regions = xr.combine_by_coords(
                    regional_datasets,
                    combine_attrs="override",
                    data_vars="all",
                    coords="minimal",
                    compat="override",
                    join="exact",
                )

                for dim in ("latitude", "longitude"):
                    if dim in combined_regions.coords:
                        _, unique_indices = np.unique(
                            combined_regions[dim].values,
                            return_index=True,
                        )

                        if len(unique_indices) != combined_regions.sizes[dim]:
                            combined_regions = combined_regions.isel(
                                {
                                    dim: np.sort(unique_indices),
                                }
                            )

            init_period_datasets.append(combined_regions)

        if len(init_period_datasets) == 1:
            combined_periods = init_period_datasets[0]
        else:
            combined_periods = xr.concat(
                init_period_datasets,
                dim="time",
                coords="minimal",
                compat="override",
                join="exact",
            )

            combined_periods = combined_periods.sortby("time")

            time_values = combined_periods["time"].values

            if np.unique(time_values).size != time_values.size:
                _, duplicate_counts = np.unique(
                    time_values,
                    return_counts=True,
                )

                raise ValueError(
                    f"Duplicate initialization times while combining "
                    f"{data_type} predictions for "
                    f"leadtime={leadtime}. "
                    f"Maximum duplicate count="
                    f"{duplicate_counts.max()}"
                )

        combined_periods = add_or_set_leadtime(
            combined_periods,
            leadtime,
        )

        leadtime_datasets.append(combined_periods)

    combined_preds = xr.concat(
        leadtime_datasets,
        dim="leadtime",
        coords="minimal",
        compat="override",
        join="outer",
    )

    combined_preds = combined_preds.sortby("leadtime")

    combined_preds = combined_preds.chunk(
        safe_chunk_spec(combined_preds)
    )

    combined_preds["leadtime"].attrs.update(
        {
            "long_name": "forecast lead time",
            "units": s.leadtime_unit.value,
        }
    )

    combined_preds["time"].attrs.update(
        {
            "long_name": "forecast initialization time",
            "standard_name": "forecast_reference_time",
        }
    )

    output_store = (
        s.output_dir / f"{data_type}_{output_suffix}.zarr"
    )

    save_zarr(
        combined_preds,
        output_store,
        chunks={"leadtime": 1},
    )

    logger.print(
        f"[green]Final combined {data_type} predictions: "
        f"{dict(combined_preds.sizes)}[/green]"
    )

    for ds in leadtime_datasets:
        try:
            ds.close()
        except Exception:
            pass

    del leadtime_datasets, combined_preds
    gc.collect()

# ==========================================================
# Baselines
# ==========================================================

def get_normalized_baseline(
    s: Settings,
    dataset: XarrayDataset,
    normalize_target: Normalize | MonthlyNormalize,
    target_sample_kwargs: dict,
    months: torch.Tensor,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
) -> torch.Tensor:
    """
    Original forecast expressed in the NN's normalized target space
    Supports all target modes and both realization-as-sample and realization-as-channel output layouts
    """
    raw_target = dataset.y.detach().float().cpu()
    n_samples, n_channels, height, width = raw_target.shape

    # Forecast values in the same raw representation as the input data
    def forecast_tensor() -> torch.Tensor:
        indices = list(dataset.target_to_input_channel_indices())
        result = dataset.x.detach().float().cpu()[:, indices]
        if result.shape != raw_target.shape:
            raise ValueError(
                "Cannot align central forecast channels with target: "
                f"{tuple(result.shape)} != {tuple(raw_target.shape)}"
            )
        return result

    # C_F - C_A, aligned with precisely the same time/member/channel layout as dataset.y
    # For deterministic anomaly-residual mode, the target uses the ensemble-mean forecast anomaly
    def climatology_difference() -> torch.Tensor:
        if fc_clim is None or an_clim is None:
            raise ValueError(
                f"Climatologies are required for target_mode={s.target_mode!r}"
            )

        ref = dataset.target_ds
        time_dim = ref.earthml.guessed_dims.time
        lat_dim = ref.earthml.guessed_dims.latitude
        lon_dim = ref.earthml.guessed_dims.longitude
        if any(dim is None for dim in (time_dim, lat_dim, lon_dim)):
            raise ValueError("Cannot identify target time/latitude/longitude dims")

        times = ref[time_dim].values
        n_times = len(times)
        n_per_init = dataset.samples_per_init
        if n_samples != n_times * n_per_init:
            raise ValueError(
                f"Sample/time mismatch: {n_samples} != {n_times} * {n_per_init}"
            )

        fc = select_clim_for_time(fc_clim, times, s.clim_period)[s.var_fc]
        an = select_clim_for_time(an_clim, times, s.clim_period)[s.var_an]

        # The deterministic residual anomaly is defined using an ensemble mean of forecast anomalies
        if s.target_mode == "anomaly_residual" and "realization" in fc.dims:
            fc = fc.mean("realization", skipna=True)

        delta = (fc - an).sel({
            lat_dim: ref[lat_dim],
            lon_dim: ref[lon_dim],
        })

        expected_grid = (height, width)
        if (delta.sizes[lat_dim], delta.sizes[lon_dim]) != expected_grid:
            raise ValueError("Climatology/target spatial dimensions differ")

        extra = set(delta.dims) - {time_dim, lat_dim, lon_dim, "realization"}
        if extra:
            raise ValueError(f"Unexpected climatology dimensions: {sorted(extra)}")

        if "realization" not in delta.dims:
            values = np.asarray(
                delta.transpose(time_dim, lat_dim, lon_dim).values
            ).copy()

            result = torch.as_tensor(values, dtype=raw_target.dtype)
            result = result[:, None, :, :].repeat_interleave(n_per_init, dim=0)
            result = result.expand(-1, n_channels, -1, -1)

        else:
            values = np.asarray(
                delta.transpose(time_dim, "realization", lat_dim, lon_dim).values
            ).copy()

            n_realizations = values.shape[1]
            result = torch.as_tensor(values, dtype=raw_target.dtype)

            if n_realizations == n_per_init and n_channels == 1:
                # Time-major samples: (T,R,H,W) -> (T*R,1,H,W)
                result = result.reshape(n_samples, 1, height, width)
            elif n_per_init == 1 and n_realizations == n_channels:
                # Realizations packed as target channels: (T,R,H,W)
                pass
            elif n_realizations == 1:
                result = result.repeat_interleave(n_per_init, dim=0)
                result = result.expand(-1, n_channels, -1, -1)
            elif n_per_init == 1 and n_channels == 1:
                # Deterministic target with ensemble climatology
                result = result.mean(dim=1, keepdim=True)
            else:
                raise ValueError(
                    "Cannot align climatology realizations with target: "
                    f"climatology={tuple(result.shape)}, "
                    f"target={tuple(raw_target.shape)}, "
                    f"samples_per_init={n_per_init}"
                )

        if result.shape != raw_target.shape:
            raise ValueError(
                "Climatology/target shape mismatch: "
                f"{tuple(result.shape)} != {tuple(raw_target.shape)}"
            )
        return result

    if s.target_mode == "analysis":
        baseline_raw = forecast_tensor()
    elif s.target_mode in {"residual", "residual_realization"}:
        baseline_raw = torch.zeros_like(raw_target)
    elif s.target_mode == "anomaly":
        baseline_raw = forecast_tensor() + climatology_difference()
    elif s.target_mode in {
        "anomaly_residual", "anomaly_residual_realization",
    }:
        baseline_raw = climatology_difference()
    else:
        raise ValueError(f"Unsupported target_mode={s.target_mode!r}")

    baseline_norm = normalize_target(
        baseline_raw,
        months=months,
        **target_sample_kwargs,
    )

    if baseline_norm.shape != raw_target.shape:
        raise ValueError(
            "Normalized baseline/target shape mismatch: "
            f"{tuple(baseline_norm.shape)} != {tuple(raw_target.shape)}"
        )

    return baseline_norm.detach().float().cpu()


def get_normalized_zero_correction_baseline(
    dataset: XarrayDataset,
    normalize_target: Normalize | MonthlyNormalize,
    target_sample_kwargs: dict,
    months: torch.Tensor,
) -> torch.Tensor:
    """Zero physical correction expressed in normalized target space."""

    baseline_raw = torch.zeros_like(
        dataset.y.detach().float().cpu()
    )

    baseline_norm = normalize_target(
        baseline_raw,
        months=months,
        **target_sample_kwargs,
    )

    return baseline_norm.detach().float().cpu()

# ==========================================================
# Test
# ==========================================================

def _test(
    test_trainer: L.Trainer,
    s: Settings,
    model,
    dataset: XarrayDataset,
    normalize_input: Normalize | MonthlyNormalize,
    normalize_target: Normalize | MonthlyNormalize,
    dataloader: DataLoader,
    preds_store: Path,
    latitudes: torch.Tensor,
    fc_clim: xr.Dataset | None = None,
    an_clim: xr.Dataset | None = None,
    log_monthly: bool = False,
    save_normalized: bool = False,
):
    logger = get_logger()

    test_trainer.test(
        model,
        dataloaders=dataloader,
    )

    preds_norm = model.test_preds.detach().float().cpu()
    targets_norm = model.test_targets.detach().float().cpu()
    masks = model.test_masks.detach().cpu()
    test_months = model.test_months.detach().cpu()

    del model.test_preds
    del model.test_targets
    del model.test_masks
    del model.test_months

    if torch.mps.is_available():
        torch.mps.empty_cache()

    if preds_norm.shape != targets_norm.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: "
            f"{preds_norm.shape} != {targets_norm.shape}"
        )

    # Calculate target kwargs for sample normalization mode passed to normalized_target
    target_sample_kwargs = {}

    if normalize_target.uses_sample_stats:
        sample_mean, sample_std = normalize_input.resolve_sample_mean_or_std(
            dataset.x.detach().float().cpu(),
            mask=dataset.x_mask.detach().cpu(),
        )

        # Select input statistics corresponding to central target variables
        central_indices = dataset.target_to_input_channel_indices()

        included = normalize_input.included_channels
        if included is None:
            raise ValueError("Input normalizer has no channel configuration")

        positions = {
            channel: position
            for position, channel in enumerate(included)
        }

        try:
            selected = [positions[index] for index in central_indices]
        except KeyError as exc:
            raise ValueError(
                "Central forecast channel is excluded from input normalization"
            ) from exc

        sample_mean = sample_mean[:, selected]
        sample_std = sample_std[:, selected]

        target_included = normalize_target.included_channels

        if target_included is None or len(selected) != len(target_included):
            raise ValueError(
                "Target/input sample-statistics channel mapping mismatch"
            )

        if normalize_target.mean_spec == "sample":
            target_sample_kwargs["mean"] = sample_mean

        if normalize_target.std_spec == "sample":
            target_sample_kwargs["std"] = sample_std

    # ----------------------------------------------------------
    # Diagnostics
    # ----------------------------------------------------------

    baseline_norm: torch.Tensor | None = None

    # Use one baseline definition for both diagnostics and saved tensors
    # Preserve the previous behavior of skipping anomaly baselines in diagnostics when normalized saving is disabled
    if save_normalized or s.target_mode in {
        "analysis", "residual", "residual_realization",
    }:
        baseline_norm = get_normalized_baseline(
            s=s,
            dataset=dataset,
            normalize_target=normalize_target,
            target_sample_kwargs=target_sample_kwargs,
            months=test_months,
            fc_clim=fc_clim,
            an_clim=an_clim,
        )

    if (
        baseline_norm is not None
        and baseline_norm.shape != targets_norm.shape
    ):
        raise ValueError(
            "Diagnostic baseline shape mismatch: "
            f"{baseline_norm.shape} != "
            f"{targets_norm.shape}"
        )

    diagnostic_table = diagnostics(
        preds=preds_norm,
        target=targets_norm,
        mask=masks,
        latitudes=latitudes,
        baseline=baseline_norm,
    )

    # ----------------------------------------------------------
    # No ML correction baseline
    # ----------------------------------------------------------

    zero_correction_norm = None

    if s.target_mode in {
        "residual",
        "residual_realization",
        "anomaly_residual",
        "anomaly_residual_realization",
    }:
        zero_correction_norm = get_normalized_zero_correction_baseline(
            dataset=dataset,
            normalize_target=normalize_target,
            target_sample_kwargs=target_sample_kwargs,
            months=test_months,
        )

        zero_diagnostics = diagnostics(
            preds=preds_norm,
            target=targets_norm,
            mask=masks,
            latitudes=latitudes,
            baseline=zero_correction_norm,
        )

        zero_table = Table(
            zero_diagnostics,
            title="Normalized diagnostics - ML contribution",
            params_name="Metric",
            nested_rows=True,
        ).table

        log_renderable(
            zero_table,
            logger=logger,
        )

        if zero_correction_norm.shape != targets_norm.shape:
            raise ValueError("Zero-correction baseline shape mismatch")

    diag_table_to_print = Table(
        diagnostic_table,
        title="Normalized tensor diagnostics",
        params_name="Metric",
        nested_rows=True,
    ).table

    log_renderable(
        diag_table_to_print,
        logger=logger,
    )

    if log_monthly:
        for month in torch.unique(test_months).sort().values:
            selected = test_months == month

            month_diagnostics = diagnostics(
                preds=preds_norm[selected],
                target=targets_norm[selected],
                mask=masks[selected],
                latitudes=latitudes,
                baseline=(
                    baseline_norm[selected]
                    if baseline_norm is not None
                    else None
                ),
            )

            monthly_diag_table_to_print = Table(
                month_diagnostics,
                title=f"Normalized diagnostics - month {int(month):02d}",
                params_name="Metric",
                nested_rows=True,
            ).table

            log_renderable(
                monthly_diag_table_to_print,
                logger=logger,
            )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    months = test_months[:preds_norm.shape[0]]

    # Save normalized datasets
    if save_normalized:
        normalized_store = preds_store.with_name(
            f"{preds_store.stem}_normalized.zarr"
        )

        input_batches = []
        target_batches = []

        for batch in dataloader:
            input_batches.append(
                batch[0].detach().float().cpu()
            )
            target_batches.append(
                batch[1].detach().float().cpu()
            )

        inputs_norm = torch.cat(input_batches, dim=0)
        targets_check = torch.cat(target_batches, dim=0)

        torch.testing.assert_close(
            targets_check,
            targets_norm,
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        )

        if baseline_norm is None:
            raise RuntimeError("Normalized baseline was not computed")

        save_normalized_fields(
            dataset=dataset,
            inputs=inputs_norm,
            targets=targets_norm,
            predictions=preds_norm,
            baseline=baseline_norm,
            filepath=normalized_store,
            baseline_zero_correction=zero_correction_norm,
        )

        del inputs_norm, targets_check
        del input_batches, target_batches

    preds = normalize_target.inverse_tensor(
        preds_norm,
        **target_sample_kwargs,
    )

    preds_ds = convert_to_xarray(preds, dataset, [s.var_an])

    preds_ds = preds_ds.chunk(safe_chunk_spec(preds_ds, dataset.input_ds)).unify_chunks()

    # Reconstruct
    if s.target_mode in ("residual", "residual_realization"):
        fc_base = dataset.input_ds[s.var_fc]
        if s.target_mode == "residual" and "realization" in fc_base.dims:
            fc_base = fc_base.mean("realization")

        fc_base = fc_base.chunk(safe_chunk_spec(fc_base, dataset.input_ds))
        preds_ds = (preds_ds[s.var_an] + fc_base).to_dataset(name=s.var_an)

    elif s.target_mode == "anomaly":
        if an_clim is None:
            raise ValueError("an_clim is required for target_mode='anomaly'.")

        an_clim_for_time = select_clim_for_time(
            an_clim,
            preds_ds.time.values,
            s.clim_period,
        )
        an_clim_for_time = an_clim_for_time.chunk(safe_chunk_spec(an_clim_for_time, dataset.target_ds))

        preds_ds = (preds_ds[s.var_an] + an_clim_for_time[s.var_an]).to_dataset(
            name=s.var_an
        )

    elif s.target_mode in ("anomaly_residual", "anomaly_residual_realization"):
        if an_clim is None:
            raise ValueError("an_clim is required for residual anomaly reconstruction.")


        an_clim_for_time = select_clim_for_time(
            an_clim,
            preds_ds.time.values,
            s.clim_period,
        )

        fc_anom = dataset.input_ds[s.var_fc] # already anomaly

        if s.target_mode == "anomaly_residual" and "realization" in fc_anom.dims:
            fc_anom = fc_anom.mean("realization")

        fc_anom = fc_anom.chunk(safe_chunk_spec(fc_anom, dataset.input_ds))
        an_clim_for_time = an_clim_for_time.chunk(safe_chunk_spec(an_clim_for_time, an_clim))

        corrected = preds_ds[s.var_an] + fc_anom + an_clim_for_time[s.var_an]
        preds_ds = corrected.to_dataset(name=s.var_an)

    save_zarr(
        preds_ds,
        preds_store,
        safe_chunk_spec(preds_ds, dataset.input_ds),
        )

    del preds_norm, preds, preds_ds
    if hasattr(model, "test_preds"):
        del model.test_preds


def make_regional_boxes(
    full_region: dict[str, tuple[float, float]] | None,
    lat_size: float = 30.0,
    lon_size: float = 30.0,
) -> list[dict[str, dict[str, tuple[float, float]]]]:
    if full_region is None:
        lat_min, lat_max = -90.0, 90.0
        lon_min, lon_max = -180.0, 180.0
    else:
        lat_min, lat_max = sorted(map(float, full_region["lat"]))
        lon_min, lon_max = sorted(map(float, full_region["lon"]))

    lat_edges = np.append(
        np.arange(lat_min, lat_max, lat_size),
        lat_max,
    )
    lon_edges = np.append(
        np.arange(lon_min, lon_max, lon_size),
        lon_max,
    )

    regions = []

    for lat0, lat1 in zip(
        lat_edges[:-1],
        lat_edges[1:],
        strict=True,
    ):
        for lon0, lon1 in zip(
            lon_edges[:-1],
            lon_edges[1:],
            strict=True,
        ):
            lat0 = float(lat0)
            lat1 = float(lat1)
            lon0 = float(lon0)
            lon1 = float(lon1)

            name = (
                f"lat_{lat0:+04.0f}_{lat1:+04.0f}_"
                f"lon_{lon0:+04.0f}_{lon1:+04.0f}"
            )

            regions.append(
                {
                    name: {
                        # Descending latitude.
                        "lat": (lat1, lat0),
                        "lon": (lon0, lon1),
                    }
                }
            )

    return regions


def experiment_stores(
    s: Settings,
    exp_name: str,
    member: NeuralMember | None = None,
) -> tuple[Path, Path, Path]:
    exp_dir = s.exp_dir / exp_name
    suffix = neural_member_suffix(member)

    return (
        exp_dir / f"train_preds{suffix}.zarr",
        exp_dir / f"val_preds{suffix}.zarr",
        exp_dir / f"test_preds{suffix}.zarr",
    )


def experiment_is_complete(
    s: Settings,
    exp_name: str,
    *,
    explicit_split: bool,
    member: NeuralMember | None = None,
) -> bool:
    exp_dir = s.exp_dir / exp_name
    suffix = neural_member_suffix(member)

    weights_file = (
        exp_dir / "weights" / f"weights{suffix}.ckpt"
    )
    training_complete_file = (
        exp_dir / f"training_complete{suffix}"
    )

    train_store, val_store, test_store = experiment_stores(
        s=s,
        exp_name=exp_name,
        member=member,
    )

    predictions_complete = (
        train_store.exists()
        and test_store.exists()
        and (
            not explicit_split
            or val_store.exists()
        )
    )

    return (
        training_complete_file.exists()
        and weights_file.exists()
        and predictions_complete
    )

# ============================================================================
# Orchestration
# ============================================================================

def replace_setting(
    s: Settings,
    parameter: str,
    value: Any,
) -> Settings:
    keys = parameter.split(".")

    if not keys or any(not key for key in keys):
        raise ValueError(
            f"Invalid parameter path: {parameter!r}"
        )

    # Top-level Settings field
    if len(keys) == 1:
        if parameter not in Settings.field_names():
            raise KeyError(
                f"Unknown Settings field: {parameter!r}"
            )

        return replace(
            s,
            **{parameter: deepcopy(value)},
        )

    # Nested dictionary field
    parent = keys[0]

    if parent not in Settings.field_names():
        raise KeyError(
            f"Unknown Settings field: {parent!r}"
        )

    nested = deepcopy(getattr(s, parent))
    target = nested

    for key in keys[1:-1]:
        if not isinstance(target, dict) or key not in target:
            raise KeyError(
                f"Unknown nested parameter: {parameter!r}"
            )

        target = target[key]

    final_key = keys[-1]

    if not isinstance(target, dict) or final_key not in target:
        raise KeyError(
            f"Unknown nested parameter: {parameter!r}"
        )

    target[final_key] = deepcopy(value)

    return replace(
        s,
        **{parent: nested},
    )


def format_ablation_value(value: Any) -> str:
    if value is None:
        return "none"

    if isinstance(value, bool):
        return str(value).lower()

    return (
        str(value)
        .replace("/", "_")
        .replace(" ", "_")
        .replace(".", "p")
    )


def generate_ablation_settings(
    base: Settings,
    ablations: Mapping[str, Sequence[Any]],
    mode: Literal["ofat", "grid"] = "ofat",
) -> Iterator[tuple[str, Settings]]:

    if mode == "ofat":
        yield "", base

        for parameter, values in ablations.items():
            for value in values:
                s = replace_setting(
                    base,
                    parameter,
                    value,
                )

                # Avoid duplicating the baseline
                if s.equals(base):
                    continue

                name = (
                    f"{parameter.replace('.', '_')}_"
                    f"{format_ablation_value(value)}"
                )

                yield name, s

    elif mode == "grid":
        parameters = list(ablations)

        for values in product(
            *(ablations[p] for p in parameters)
        ):
            s = base
            name_parts = []

            for parameter, value in zip(
                parameters,
                values,
            ):
                s = replace_setting(
                    s,
                    parameter,
                    value,
                )

                name_parts.append(
                    f"{parameter.replace('.', '_')}_"
                    f"{format_ablation_value(value)}"
                )

            name = "__".join(name_parts)

            yield name, s

    else:
        raise ValueError(
            f"Unsupported ablation mode: {mode!r}"
        )


if __name__ == "__main__":
    main()
