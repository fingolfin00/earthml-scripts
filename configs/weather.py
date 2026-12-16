from pathlib import Path
from typing import Literal

from earthml import Settings, LeadtimeUnit, ClimPeriod, ExperimentConfig


# Weather
# EXPERIMENT_NAME = "weather_atmo"
# EXPERIMENT_NAME = "weather_atmo_architecture"
# EXPERIMENT_NAME = "weather_atmo_debug"
EXPERIMENT_NAME = "weather_atmo_debug_separated"
# EXPERIMENT_NAME = "weather_atmo_debug_cudnn"
# EXPERIMENT_NAME = "weather_atmo_seed"
# EXPERIMENT_NAME = "weather_atmo_residual_normalization"
# EXPERIMENT_NAME = "weather_atmo_variables"
# EXPERIMENT_NAME = "weather_atmo_normalization_ablation"
# EXPERIMENT_NAME = "weather_atmo_one_year_test"
# EXPERIMENT_NAME = "weather_atmo_encoding_short"
# EXPERIMENT_NAME = "weather_atmo_encoding"
# EXPERIMENT_NAME = "weather_atmo_ablation"
# EXPERIMENT_NAME = "weather_atmo_target"
# EXPERIMENT_NAME = "weather_atmo_short_zero_vs_replicate_padding"

EXPERIMENTS_ROOT = Path(f"/work/cmcc/jd19424/ML/MLBC/experiments/{EXPERIMENT_NAME}")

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
}


def make_settings(var: str, region_name: str, region_location: dict | None) -> Settings:
    return Settings(
        root_dir=None,
        data_root_dir=Path("/work/cmcc/jd19424/ML/MLBC/data/weather_atmo"),
        exp_root_dir=EXPERIMENTS_ROOT,
        plot_root_dir=Path(f"/work/cmcc/jd19424/ML/MLBC/plots/{EXPERIMENT_NAME}"),
        profiling_root_dir=Path(f"/work/cmcc/jd19424/ML/MLBC/profiling/{EXPERIMENT_NAME}"),

        extra_suffix_folder="",
        # extra_suffix_folder="depth5_baseC64RR16_CKS7",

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
            # 24,
            # 36,
            # 48,
            # 60,
            # 72,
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
        region_name=region_name,
        region=region_location,

        # clim_period=ClimPeriod.MONTH,
        clim_period=ClimPeriod.MONTH_HOUR,

        target_mode="residual",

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
        # normalization_target_mean="channel",
        normalization_target_mean=0, # residual
        normalization_target_std="channel",

        sample_target_mean="input", # only for sample modes
        sample_target_std="input", # only for sample modes

        extra_input_variables=(
            # "mslp",
            # # "t2m",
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
        max_epochs=2,
        early_stopping_patience=2,
        # max_epochs=100,
        # early_stopping_patience=30,
        trainer_precision="bf16-mixed",
        interpolate_analysis=False,
    )


CONFIG = ExperimentConfig(
    root=EXPERIMENTS_ROOT,
    settings_factory=make_settings,
    variables=VARIABLES,
    regions=REGIONS,
    ablations=ABLATIONS,
    ablation_mode=ABLATION_MODE,
)
