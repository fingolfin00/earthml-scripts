from collections.abc import Iterator
from typing import Literal
from types import ModuleType

from importlib import import_module

from dataclasses import replace
from functools import partial

from pathlib import Path

import sys
# Support direct execution from run/
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from earthml import Settings, ExperimentConfig

from machines.profile import ExperimentPaths, MachineProfile

# ==========================================================
# Selection
# ==========================================================

EXPERIMENT_TYPE: Literal["weather", "seasonal"] = "seasonal"
MACHINE_NAME: Literal["juno", "macstudio"] = "macstudio"

# ==========================================================
# Configuration loading
# ==========================================================

CONFIG = import_module(f"experiments.{EXPERIMENT_TYPE}")
MACHINE: MachineProfile = import_module(f"machines.{MACHINE_NAME}").MACHINE

TRAIN_SETTINGS = replace(
    CONFIG.TRAIN_SETTINGS,
    torch_workers=MACHINE.torch_workers,
    cudnn_benchmark=MACHINE.cudnn_benchmark,
)

TEST_SETTINGS = replace(
    CONFIG.TEST_SETTINGS,
    torch_workers=MACHINE.torch_workers,
)

# ==========================================================
# Factories
# ==========================================================

def make_settings(
    var: str,
    region_name: str,
    region_location: dict | None,
    *,
    paths: ExperimentPaths,
    config: ModuleType,
) -> Settings:
    model_fc, model_an = config.VARIABLE_MODELS.get(
        var,
        config.DEFAULT_MODELS,
    )

    return replace(
        config.SETTINGS,

        **paths.settings_kwargs(),

        var_file_fc=var,
        var_file_an=var,
        var_fc=var,
        var_an=var,

        model_fc=model_fc,
        model_an=model_an,

        region_name=region_name,
        region=region_location,
    )


def extra_configurations(
    base: Settings,
    *,
    config: ModuleType,
) -> Iterator[tuple[str, Settings, str | None]]:

    for name, overrides in config.EXTRA_CONFIGURATIONS.items():
        overrides = overrides.copy()

        output_suffix = overrides.pop(
            "output_suffix",
            None,
        )

        yield (
            name,
            replace(base, **overrides),
            output_suffix,
        )


def make_config(
    machine: MachineProfile,
    *,
    config: ModuleType,
    experiment_name: str | None = None,
) -> ExperimentConfig:
    if experiment_name is None:
        experiment_name = config.EXPERIMENT_NAME

    paths = machine.experiment_paths(
        EXPERIMENT_TYPE,
        experiment_name,
    )

    return ExperimentConfig(
        root=paths.exp_root_dir,
        settings_factory=partial(
            make_settings,
            paths=paths,
            config=config,
        ),
        variables=config.VARIABLES,
        regions=config.REGIONS,
        ablations=config.ABLATIONS,
        ablation_mode=config.ABLATION_MODE,
        extra_configurations=(
            partial(extra_configurations, config=config)
            if config.EXTRA_CONFIGURATIONS
            else None
        ),
    )

# ==========================================================
# Campaign selection
# ==========================================================

def get_selection(
    *,
    verbose: bool = False,
) -> tuple[Path, list[Settings]]:

    config = make_config(MACHINE, config=CONFIG)

    settings = list(config.iter_settings(verbose=verbose))

    if not settings:
        raise RuntimeError(f"No experiments generated for {config.root}")

    return config.root, settings
