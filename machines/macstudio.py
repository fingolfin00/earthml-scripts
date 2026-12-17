from pathlib import Path

from .profile import ExperimentPaths, MachineProfile


SEASONAL_ROOT = Path.home() / "ML" / "training" / "seasonal"

MACHINE = MachineProfile(
    name="macstudio",
    layouts={
        "seasonal": ExperimentPaths(
            root_dir=SEASONAL_ROOT,
            data_root_dir=None,
            exp_root_dir=SEASONAL_ROOT,
            plot_root_dir=None,
            profiling_root_dir=None,
            orography_path=SEASONAL_ROOT / "data" / "input" / "era5_orography.zarr",
        ),
    },
    torch_workers=0,
    cudnn_benchmark=False,
)
