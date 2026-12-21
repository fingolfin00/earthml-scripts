
import sys
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

# Support direct execution from plots/
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from earthml import Settings

from machines.profile import MachineProfile
from utils.selection import select_saved_experiments

# ==========================================================
# Experiment selection
# ==========================================================

EXPERIMENT_TYPE: Literal["weather", "seasonal"] = "seasonal"
MACHINE_NAME: Literal["juno", "macstudio"] = "macstudio"

EXPERIMENT_NAME = "experiments_target_large_net_channel_norm"

VARIABLES: list[str] | None = [
    # Atmosphere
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

REGIONS: list[str] | None = [
    "World",
    # "ConUS",
    # "Europe",
    # "Pacific",
]

FILTERS: dict[str, Any] = {
    # "net_name": "SmaAt_UNet",
    # "target_mode": "residual",
    # "loss_name": "GeoMaskedMSELoss",

    # "smaatunet_kwargs": {
    #     "conv_kernel_size": 5,
    # },

    # "normalization_input_mean": "channel",
    # "normalization_input_std": "channel",
    # "normalization_target_mean": "0",
    # "normalization_target_std": "channel",

    # "seasonal_encoding": True,
    # "ensemble_encoding": True,
    # "input_realization_avg": True,

    # "train_subsamples": 264,
    # "extra_suffix_folder": "",
}

# ==========================================================
# Machine configuration
# ==========================================================

MACHINE: MachineProfile = import_module(
    f"machines.{MACHINE_NAME}"
).MACHINE

PATHS = MACHINE.experiment_paths(
    EXPERIMENT_TYPE,
    EXPERIMENT_NAME,
)

# ==========================================================
# Paths
# ==========================================================

EXPERIMENTS_ROOT = PATHS.exp_root_dir

PLOT_ROOT = (
    PATHS.plot_root_dir
    if PATHS.plot_root_dir is not None
    else EXPERIMENTS_ROOT / "plots"
)

COMMON_PLOT_DIR = PLOT_ROOT / "common"

OROGRAPHY_PATH = PATHS.orography_path

# ==========================================================
# Plot configuration
# ==========================================================

PLOT_CONFIG_MODULES = {
    "weather": "plots.configs.settings_plot_weather_atmo",
    "seasonal": "plots.configs.settings_plot_seasonal",
}

PLOT_CONFIG = import_module(
    PLOT_CONFIG_MODULES[EXPERIMENT_TYPE]
)

VARIABLE_PLOT_CONFIG = PLOT_CONFIG.VARIABLE_PLOT_CONFIG
IMPROVEMENT_PLOT_CONFIG = PLOT_CONFIG.IMPROVEMENT_PLOT_CONFIG

# ==========================================================
# Matplotlib configuration
# ==========================================================

MATPLOTLIB_BACKEND: str | None = "Agg"

def configure_matplotlib() -> None:
    """Configure the plotting backend before importing pyplot."""

    if MATPLOTLIB_BACKEND is not None:
        import matplotlib

        matplotlib.use(MATPLOTLIB_BACKEND)

# ==========================================================
# Campaign selection
# ==========================================================

def get_selection() -> tuple[Path, list[Settings]]:
    """Discover the selected saved experiment configurations."""

    return select_saved_experiments(
        MACHINE,
        EXPERIMENT_TYPE,
        EXPERIMENT_NAME,
        variables=VARIABLES,
        regions=REGIONS,
        filters=FILTERS,
    )
