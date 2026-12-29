from typing import Literal

from earthml import (
    Settings,
    LeadtimeUnit,
    ClimPeriod,
    ParallelDimension,
)

from earthml.experiments import (
    ExecutionSettings,
    InferenceSettings,
)

from earthml.logging import (
    LoggingMode,
    DiagnosticSelection,
)

# =================================
# Experiment settings
# =================================

# EXPERIMENT_NAME = "experiments"
# EXPERIMENT_NAME = "experiments_target_large_net_channel_norm"
EXPERIMENT_NAME = "experiments_encoding_small_net"

TRAIN_SETTINGS = ExecutionSettings(
    force_retrain=False,
    dry_run=False,
    deterministic=False,
    channels_last=False,
    profiling_mode="off",
    log_every_n_steps=1,
)

TEST_SETTINGS = InferenceSettings(
    weights="best",
    force_inference=False,
    save_normalized_fields=False,
    remove_intermediate_predictions=True,
    deterministic=False,
    cudnn_benchmark=False,
    channels_last=False,
    log_monthly=False,
)

# Train and test parallelization settings
# Empty: sequential execution
PARALLEL_BY: tuple[ParallelDimension, ...] = (
    # "configuration",
    # "variable",
    # "region",
    # "leadtime",
    # "init_period",
    # "regional_subdivision",
    # "neural_member",
)

# Consolidation requires complete configurations
CONSOLIDATE_PARALLEL_BY: tuple[ParallelDimension, ...] = (
    # "configuration",
)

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
    # Ocean
    # "mlotst",
    # "ssh",
    # "sss",
    # "t20d",
]

# ---------------------------------
# Ablation
# ---------------------------------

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
    #     128,
    # ],
    # "smaatunet_kwargs.depth": [
    #     3,
    #     # 7,
    # ],
    # "smaatunet_kwargs.kernels_per_layer": [
    #     1,
    #     3,
    # ],
    # "smaatunet_kwargs.conv_kernel_size": [
    #     3,
    #     7,
    # ],
    # "smaatunet_kwargs.use_cbam": [
    #     False,
    # ],
    # "smaatunet_kwargs.use_unet_skip_connections": [
    #     False,
    # ],
    # "seed": [
    #     41,
    #     42,
    #     43,
    #     44,
    # ],
    # "target_mode": [
    #     # "analysis",
    #     # "anomaly",
    #     "residual",
    #     "residual_realization",
    #     "anomaly_residual",
    #     "anomaly_residual_realization",
    # ],
    # "climatology_encoding": [
    #     True,
    # ],
    # "climatology_error_encoding": [
    #     True,
    # ],
    # "temporal_evolution_encoding": [
    #     (-1,),
    #     (-2, -1),
    #     (-3, -2, -1),
    #     (-4, -3, -2, -1),
    # ],
    # "seasonal_encoding": [
    #     True,
    # ],
    # "ensemble_encoding": [
    #     True,
    # ],
    # "spatial_encoding": [
    #     True,
    # ],
    # "orography_encoding": [
    #     True,
    # ],
    # "extra_input_variables": [
    #     ("sst",),
    #     ("mslp", "u10", "v10", "tprate", "d2m", "sst"),
    # ],
}

# ---------------------------------
# Extra ablation experiments
# ---------------------------------

EXTRA_CONFIGURATIONS = {
#     "climatology_both": dict(
#         climatology_encoding=True,
#         climatology_error_encoding=True,
#     ),
#
#     "core_encodings": dict(
#         climatology_encoding=True,
#         climatology_error_encoding=True,
#         temporal_evolution_encoding=(-2, -1),
#         seasonal_encoding=True,
#     ),
#
#     "core_encodings_long_temp": dict(
#         climatology_encoding=True,
#         climatology_error_encoding=True,
#         temporal_evolution_encoding=(-4, -3, -2, -1),
#         seasonal_encoding=True,
#     ),
#
#     "core_encodings_variables": dict(
#         climatology_encoding=True,
#         climatology_error_encoding=True,
#         temporal_evolution_encoding=(-2, -1),
#         extra_input_variables=("mslp", "u10", "v10", "tprate", "d2m", "sst"),
#         seasonal_encoding=True,
#     ),
#
#     "all_encodings": dict(
#         climatology_encoding=True,
#         climatology_error_encoding=True,
#         temporal_evolution_encoding=(-2, -1),
#         extra_input_variables=("mslp", "u10", "v10", "tprate", "d2m", "sst"),
#         seasonal_encoding=True,
#         ensemble_encoding=True,
#         spatial_encoding=True,
#         orography_encoding=True,
#     ),
}

# =================================
# Logging
# =================================

LOGGING_MODE: LoggingMode = "auto"

DIAGNOSTICS: DiagnosticSelection = (
    # "normalization",
    # "month_sampler",
)

# =================================
# Experiment Settings
# =================================

DEFAULT_MODELS = ("sps4_atmo", "era5")
VARIABLE_MODELS = {
    "mlotst": ("sps4_ocean", "oras5"),
    "ssh": ("sps4_ocean", "oras5"),
    "sss": ("sps4_ocean", "oras5"),
    "t20d": ("sps4_ocean", "oras5"),
}

SETTINGS = Settings(
    extra_suffix_folder="",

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
    seasonal_window_size=3,
    # seasonal_window_size=1,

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

    clim_period=ClimPeriod.MONTH,

    target_mode="anomaly_residual",

    # seed=(41, 42),
    # neural_repeats=2,
    seed=42,
    neural_repeats=1,

    channel_representation="variable",
    # output_realizations="ensemble",
    output_realizations="deterministic",

    split_strategy="explicit",
    shuffle_train_batch=True,

    validation_monitor="loss",
    validation_monitor_space="normalized",

    # Neural metrics
    metrics_train=(
        "bias",
        "mae",
        "rmse",
        # "crmse",
        # "std_ratio",
        # "tcc",
        # "scc",
        # "grad_rmse",
        # "spectral_power_error",
        # "high_freq_power_ratio",
    ),

    metrics_validation=(
        "bias",
        "mae",
        "rmse",
        "crmse",
        "std_ratio",
        "tcc",
        "scc",
        # "grad_rmse",
        # "rmse_skill",
        # "mae_skill",
        # "degradation_fraction",
        "spectral_power_error",
        "high_freq_power_ratio",
    ),

    metrics_validation_physical=(
        "bias",
        "mae",
        "rmse",
        "crmse",
        "grad_rmse",
        "rmse_skill",
        "mae_skill",
        "degradation_fraction",
    ),

    metrics_test=(
        "bias",
        "mae",
        "rmse",
        "crmse",
        "std_ratio",
        "tcc",
        "scc",
        "grad_rmse",
        "rmse_skill",
        "mae_skill",
        "degradation_fraction",
        "spectral_power_error",
        "high_freq_power_ratio",
    ),

    normalization="full",

    normalization_input_mean="sample",
    normalization_input_std="sample",
    # normalization_target_mean="channel",
    normalization_target_mean=0, # residual
    normalization_target_std="sample",

    sample_target_mean="input", # only for sample modes
    sample_target_std="input", # only for sample modes

    extra_input_variables=(
      # "mslp",
      # # "t2m",
      # "u10",
      # "v10",
      # "tprate",
      # "d2m",
      # "sst",
    ),

    climatology_encoding=False,
    climatology_error_encoding=False,
    temporal_evolution_encoding=(
        # -2,
        # -1,
    ),
    seasonal_encoding=False, # automatically set to False if channel_representation="init_period"
    ensemble_encoding=False,
    spatial_encoding=False,
    orography_encoding=False,

    input_realization_avg=False, # pass esemble mean for input

    # NN
    net_name="SmaAt_UNet",
    # smaatunet_kwargs=dict(
    #     reduction_ratio=16,
    #     depth=5,
    #     kernels_per_layer=2,
    #     conv_kernel_size=7,
    #     cbam_kernel_size=7,
    #     base_channels=64,
    #     bilinear=True,
    #     use_cbam=True,
    #     use_unet_skip_connections=True,
    #     # longitude_padding = "circular", # global (seasonal)
    #     # longitude_padding="zero", # creates artifacts near the border
    #     # longitude_padding = "replicate", # regional (weather)
    # ),

    # Small UNet (optimized)
    smaatunet_kwargs=dict(
        reduction_ratio=8,
        depth=2,
        kernels_per_layer=4,
        conv_kernel_size=3,
        cbam_kernel_size=7,
        base_channels=16,
        bilinear=True,
        use_cbam=False,
        use_unet_skip_connections=True,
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

    # loss_name="GeoMaskedHuberLoss",
    # loss_kwargs=dict(
    #     delta=1.0,
    #     eps=1e-8,
    # ),

    # loss_name="GeoMaskedMSEMultiScaleLoss", # latitudes are injected automatically
    # loss_kwargs=dict(
    #     scales_degrees=(30.0, 60.0, 120.0), # scales_degrees are converted automatically to pool_kernel_sizes
    #     scale_weights=(0.1, 0.4, 0.5),
    #     lambda_multiscale=0.5,
    #     lambda_batch_mean=1.0,
    #     pool_stride=3,
    #     eps=1e-8,
    # ),

    # loss_name="SpatialCVaRMSELoss",
    # loss_kwargs=dict(
    #     spatial_patch_size_degrees=10.0,
    #     cvar_fraction=0.2,
    #     lambda_cvar=0.2,
    #     patch_reduction="sample",
    #     min_valid_fraction=0.25,
    #     eps=1e-8,
    # ),

    # loss_name="SpatialDegradationMSELoss",
    # loss_kwargs=dict(
    #     spatial_patch_size_degrees=10.0,
    #     lambda_degradation=0.2,
    #     degradation_fraction=0.2,
    #     relative_floor_fraction=0.02,
    #     patch_reduction="sample",
    #     min_valid_fraction=0.25,
    #     eps=1e-8,
    # ),

    init_learning_rate=1e-3,
    # weight_decay=1e-3,
    weight_decay=1e-2,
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
    early_stopping_patience=12,

    trainer_precision="32-true",
    interpolate_analysis=True,
)
