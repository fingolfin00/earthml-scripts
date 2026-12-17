from pathlib import Path

from .profile import ExperimentPaths, MachineProfile


ROOT_DIR = Path("/work/cmcc/jd19424/ML/MLBC")

MACHINE = MachineProfile(
    name="juno",
    layouts={
        "weather": ExperimentPaths(
            root_dir=None,
            data_root_dir=ROOT_DIR / "data" / "weather_atmo",
            exp_root_dir=ROOT_DIR / "experiments",
            plot_root_dir=ROOT_DIR / "plots",
            profiling_root_dir=ROOT_DIR / "profiling",
            orography_path=ROOT_DIR / "data" / "orography" / "era5_orography.zarr",
        ),
    },
    torch_workers=4,
    cudnn_benchmark=True,
)
