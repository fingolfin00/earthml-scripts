
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from earthml import Settings, get_experiment_configs

from machines.profile import MachineProfile

# ==========================================================
# Saved experiment selection
# ==========================================================

def select_saved_experiments(
    machine: MachineProfile,
    experiment_type: Literal["weather", "seasonal"],
    experiment_name: str,
    *,
    variables: Sequence[str] | None = None,
    regions: Sequence[str] | None = None,
    filters: Mapping[str, Any] | None = None,
) -> tuple[Path, list[Settings]]:
    """Discover saved experiments using the selected machine.

    Variables and regions restrict the selection when provided.
    Additional filters are matched against the saved scientific settings.

    Machine-specific filesystem paths are relocated without modifying
    the saved scientific configuration.
    """

    # ----------------------------------------------------------
    # Experiment paths
    # ----------------------------------------------------------

    paths = machine.experiment_paths(
        experiment_type,
        experiment_name,
    )

    root = paths.exp_root_dir

    if not root.is_dir():
        raise FileNotFoundError(
            f"Experiment campaign directory does not exist: {root}"
        )

    # ----------------------------------------------------------
    # Configuration filters
    # ----------------------------------------------------------

    selection_filters = dict(filters or {})

    if variables is not None:
        if "var_fc" in selection_filters:
            raise ValueError(
                "Specify variable selection through variables or "
                "filters['var_fc'], not both."
            )

        selection_filters["var_fc"] = set(variables)

    if regions is not None:
        if "region_name" in selection_filters:
            raise ValueError(
                "Specify region selection through regions or "
                "filters['region_name'], not both."
            )

        selection_filters["region_name"] = set(regions)

    # ----------------------------------------------------------
    # Experiment discovery
    # ----------------------------------------------------------

    settings = [
        paths.relocate_saved_settings(s)
        for s in get_experiment_configs(
            root,
            **selection_filters,
        )
    ]

    settings.sort(
        key=lambda s: str(s.exp_dir.resolve())
    )

    if not settings:
        raise RuntimeError(
            f"No matching experiments found in {root}\n"
            f"Selection filters: {selection_filters}"
        )

    return root, settings
