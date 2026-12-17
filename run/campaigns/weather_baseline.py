from functools import partial

from earthml import ExperimentConfig
from experiments.weather import make_settings
from machines.profile import MachineProfile


# Weather
EXPERIMENT_NAME = "weather_atmo"
# EXPERIMENT_NAME = "weather_atmo_debug"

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


def make_config(
    machine: MachineProfile,
    *,
    experiment_name: str = EXPERIMENT_NAME,
) -> ExperimentConfig:
    paths = machine.experiment_paths("weather", experiment_name)
    return ExperimentConfig(
        root=paths.exp_root_dir,
        settings_factory=partial(make_settings, paths=paths),
        variables=VARIABLES,
        regions=REGIONS,
    )
