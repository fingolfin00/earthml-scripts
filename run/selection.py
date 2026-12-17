
import sys
from pathlib import Path

# Support direct execution from run/
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from earthml import Settings, ParallelDimension

from machines.selection import MACHINE


# ==========================================================
# Campaign
# ==========================================================

from campaigns.seasonal_baseline import make_config
# from campaigns.seasonal_ablation import make_config
# from campaigns.weather_baseline import make_config
# from campaigns.weather_ablation import make_config


# ==========================================================
# Parallelization
# ==========================================================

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


# ==========================================================
# Campaign selection
# ==========================================================

def get_selection() -> tuple[Path, list[Settings]]:
    config = make_config(MACHINE)
    settings = list(config.iter_settings())

    if not settings:
        raise RuntimeError(
            f"No experiments generated for {config.root}"
        )

    return config.root, settings
