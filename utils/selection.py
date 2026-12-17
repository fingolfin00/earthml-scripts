
from pathlib import Path
from typing import Literal

from earthml import Settings, get_experiment_configs

from machines.profile import MachineProfile


def select_saved_experiments(
    machine: MachineProfile,
    experiment_type: Literal["weather", "seasonal"],
    experiment_name: str,
    *,
    variables: list[str],
    regions: list[str],
    filters: dict | None = None,
) -> tuple[Path, list[Settings]]:
    """Discover saved experiments using the selected machine."""

    paths = machine.experiment_paths(
        experiment_type,
        experiment_name,
    )

    root = paths.exp_root_dir

    settings = [
        paths.relocate_saved_settings(s)
        for s in get_experiment_configs(
            root,
            var_fc=set(variables),
            region_name=set(regions),
            **(filters or {}),
        )
    ]

    settings.sort(
        key=lambda s: str(s.exp_dir.resolve())
    )

    if not settings:
        raise RuntimeError(
            f"No matching experiments found in {root}"
        )

    return root, settings
