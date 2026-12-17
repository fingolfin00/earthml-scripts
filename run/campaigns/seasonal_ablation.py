from dataclasses import replace
from typing import Literal

from earthml import ExperimentConfig
from campaigns.seasonal_baseline import make_config as make_baseline_config
from machines.profile import MachineProfile


# EXPERIMENT_NAME = "weather_atmo_ablation_samples"
# EXPERIMENT_NAME = "weather_atmo_architecture"
# EXPERIMENT_NAME = "weather_atmo_encoding"
# EXPERIMENT_NAME = "weather_atmo_target"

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


def make_config(machine: MachineProfile) -> ExperimentConfig:
    return replace(
        make_baseline_config(machine, experiment_name=EXPERIMENT_NAME),
        ablations=ABLATIONS,
        ablation_mode=ABLATION_MODE,
    )
