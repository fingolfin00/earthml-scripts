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

EXPERIMENT_NAME = "weather_atmo"
# EXPERIMENT_NAME = "weather_atmo_debug"
# EXPERIMENT_NAME = "weather_atmo_residual_normalization"
# EXPERIMENT_NAME = "weather_atmo_ablation_samples"
# EXPERIMENT_NAME = "weather_atmo_architecture"
# EXPERIMENT_NAME = "weather_atmo_encoding_small_net"
# EXPERIMENT_NAME = "weather_atmo_encoding_large_net"
# EXPERIMENT_NAME = "weather_atmo_target"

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
    "configuration",
    # "variable",
    # "region",
    "leadtime",
    # "init_period",
    # "regional_subdivision",
    # "neural_member",
)

# Consolidation requires complete configurations
CONSOLIDATE_PARALLEL_BY: tuple[ParallelDimension, ...] = (
    "configuration",
)

REGIONS = {
    "ConUS": {
        "lon": (-130, -60),
        "lat": (50, 25),
    },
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
    # "World": None,
}

VARIABLES = [
    # Atmo
    # "mslp",
    "t2m",
    # "d2m",
    # "u10",
    # "v10",
    # "tcc",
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
    #     "analysis",
    #     "residual",
    #     "residual_realization",
    #     "anomaly",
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
    #     (-4, -3, -2, -1),
    # ],
    # "extra_input_variables": [
    #     ("mslp",),
    #     ("u10", "v10"),
    #     ("tcc",),
    #     ("d2m",),
    #     ("mslp", "u10", "v10", "tcc", "d2m"),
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
}

# ---------------------------------
# Extra ablation experiments
# ---------------------------------

EXTRA_CONFIGURATIONS = {
    # Encoding ablation

    # "climatology_error": dict(
    #     climatology_error_encoding=True,
    # ),

    # "climatology_both": dict(
    #     climatology_encoding=True,
    #     climatology_error_encoding=True,
    # ),

    # "temporal_evolution": dict(
    #     temporal_evolution_encoding=(-4, -3, -2, -1),
    # ),

    # "core_encodings": dict(
    #     climatology_encoding=True,
    #     climatology_error_encoding=True,
    #     temporal_evolution_encoding=(-4, -3, -2, -1),
    # ),

    # "core_encodings_variables": dict(
    #     climatology_encoding=True,
    #     climatology_error_encoding=True,
    #     temporal_evolution_encoding=(-4, -3, -2, -1),
    #     extra_input_variables=("mslp", "u10", "v10", "tcc", "d2m"),
    # ),

    # "all_encodings": dict(
    #     climatology_encoding=True,
    #     climatology_error_encoding=True,
    #     temporal_evolution_encoding=(-4, -3, -2, -1),
    #     extra_input_variables=("mslp", "u10", "v10", "tcc", "d2m"),
    #     seasonal_encoding=True,
    #     ensemble_encoding=True,
    #     spatial_encoding=True,
    #     orography_encoding=True,
    # ),

    # Normalization ablation

    # "channel_centered_target": dict(
    #     normalization_target_mean="channel",
    # ),

    # "sample_input": dict(
    #     normalization_input_mean="sample",
    #     normalization_input_std="sample",
    # ),

    # "sample_input_mean": dict(
    #     normalization_input_mean="sample",
    # ),

    # "sample_input_std": dict(
    #     normalization_input_std="sample",
    # ),

    # "sample_target_std": dict(
    #     normalization_target_std="sample",
    #     sample_target_std="input",
    # ),

    # "full_sample": dict(
    #     normalization_input_mean="sample",
    #     normalization_input_std="sample",
    #     normalization_target_std="sample",
    #     sample_target_std="input",
    # ),

    # "full_sample_centered_target": dict(
    #     normalization_input_mean="sample",
    #     normalization_input_std="sample",
    #     normalization_target_mean="channel",
    #     normalization_target_std="sample",
    #     sample_target_std="input",
    # ),

    # "unscaled_target": dict(
    #     normalization_target_std=1,
    # ),

    # "unscaled_input": dict(
    #     normalization_input_mean=0,
    #     normalization_input_std=1,
    # ),

    # "no_normalization": dict(
    #     normalization_input_mean=0,
    #     normalization_input_std=1,
    #     normalization_target_mean=0,
    #     normalization_target_std=1,
    # ),
}

# =================================
# Logging
# =================================

LOGGING_MODE: LoggingMode = "auto"

DIAGNOSTICS: DiagnosticSelection = (
    "normalization",
    # "month_sampler",
)

# =================================
# Experiment Settings
# =================================

DEFAULT_MODELS = ("forecast", "analysis")
VARIABLE_MODELS = {}

SETTINGS = Settings(
    extra_suffix_folder="",
    # extra_suffix_folder="depth5_baseC64RR16_CKS7",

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
    # train_subsamples=264,
    # val_subsamples=128,
    # val_subsamples=72, # ablation

    # separate_training_by_init_period=ClimPeriod.MONTH,
    separate_training_by_init_period=None,

    regional_training=False,
    regional_training_lat_size=60.0,
    regional_training_lon_size=30.0,

    # clim_period=ClimPeriod.MONTH,
    clim_period=ClimPeriod.MONTH_HOUR,

    target_mode="residual",

    # seed=(41, 42, 18, 7),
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

    normalization_input_mean="channel",
    normalization_input_std="channel",
    # normalization_target_mean="channel",
    normalization_target_mean=0, # residual
    normalization_target_std="channel",

    sample_target_mean="input", # only for sample modes
    sample_target_std="input", # only for sample modes

    extra_input_variables=(
        "mslp",
        # "t2m",
        "u10",
        "v10",
        "tcc",
        "d2m",
    ),

    climatology_encoding=True,
    climatology_error_encoding=True,
    temporal_evolution_encoding=(
        -4,
        -3,
        -2,
        -1,
    ),
    seasonal_encoding=True, # automatically set to False if channel_representation="init_period"
    ensemble_encoding=True,
    spatial_encoding=True,
    orography_encoding=True,

    input_realization_avg=False, # pass esemble mean for input

    # NN
    net_name="SmaAt_UNet",
    smaatunet_kwargs=dict(
        reduction_ratio=16,
        depth=5,
        kernels_per_layer=2,
        conv_kernel_size=7,
        cbam_kernel_size=7,
        base_channels=64,
        bilinear=True,
        use_cbam=True,
        use_unet_skip_connections=True,
        # longitude_padding="circular", # global (seasonal)
        # longitude_padding="zero", # creates artifacts near the border
        # longitude_padding="replicate", # regional (weather)
    ),

    # Small UNet for quick tests
    # smaatunet_kwargs=dict(
    #     reduction_ratio=8,
    #     depth=2,
    #     kernels_per_layer=1,
    #     conv_kernel_size=3,
    #     cbam_kernel_size=7,
    #     base_channels=16,
    #     bilinear=True,
    #     use_cbam=False,
    #     use_unet_skip_connections=True,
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

    # loss_name="GeoMaskedHuberLoss",
    # loss_kwargs=dict(
    #     delta=1.0,
    #     eps=1e-8,
    # ),

    # loss_name="GeoMaskedMSEMultiScaleLoss", # latitudes are injected automatically
    # loss_kwargs=dict(
    #     scales_degrees=(2.0, 5.0, 10.0), # scales_degrees are converted automatically to pool_kernel_sizes
    #     scale_weights=(0.2, 0.3, 0.5),
    #     lambda_multiscale=0.5,
    #     lambda_batch_mean=1.0,
    #     pool_stride=None,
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

    # init_learning_rate=1e-4,
    init_learning_rate=1e-3,
    # weight_decay=1e-4,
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
    max_epochs=100,
    early_stopping_patience=30,
    trainer_precision="bf16-mixed",
    interpolate_analysis=False,
)
