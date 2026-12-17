from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from earthml import Settings
from earthml.base.settings import CONFIG_COMPARE_IGNORE


@dataclass(frozen=True)
class ExperimentPaths:
    """Filesystem layout; for_experiment() resolves the campaign directories"""

    exp_root_dir: Path
    root_dir: Path | None = None
    data_root_dir: Path | None = None
    plot_root_dir: Path | None = None
    profiling_root_dir: Path | None = None
    orography_path: Path | None = None

    def for_experiment(
        self,
        name: str,
    ) -> "ExperimentPaths":
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid experiment campaign name: {name!r}")

        return replace(
            self,
            exp_root_dir=self.exp_root_dir / name,
            plot_root_dir=(self.plot_root_dir / name if self.plot_root_dir is not None else None),
            profiling_root_dir=(self.profiling_root_dir / name if self.profiling_root_dir is not None else None),
        )

    def settings_kwargs(self) -> dict:
        return asdict(self)

    def relocate_saved_settings(
        self,
        s: Settings,
    ) -> Settings:
        """
        Use this machine's roots but retain the saved scientific settings.

        Experiment discovery has already resolved exp_root_dir from the
        location of config.json. Do not redirect that experiment elsewhere.
        The orography path is part of the current scientific identity, so it
        is never silently replaced when loading saved experiments.
        """
        return replace(
            s,
            root_dir=self.root_dir,
            data_root_dir=self.data_root_dir,
            plot_root_dir=self.plot_root_dir,
            profiling_root_dir=self.profiling_root_dir,
        )


@dataclass(frozen=True)
class MachineProfile:
    name: str
    layouts: Mapping[str, ExperimentPaths]
    torch_workers: int = 0
    cudnn_benchmark: bool = False

    def experiment_paths(
        self,
        family: str,
        name: str,
    ) -> ExperimentPaths:
        try:
            layout = self.layouts[family]
        except KeyError:
            raise ValueError(
                f"Machine {self.name!r} has no {family!r} data layout configured. "
                "Add its actual filesystem paths to the machine profile."
            ) from None

        return layout.for_experiment(name)


def match_saved_settings(expected: Settings) -> Settings:
    """
    Validate a saved configuration and use the explicitly selected roots.

    For disabled orography, preserve the saved, unused path to retain the
    existing config hash. Active orography remains part of scientific identity
    and a path change is deliberately rejected by the normal config comparison.
    No saved files are changed. EarthML revalidates under its configuration lease.
    """
    if not expected.config_path.is_file():
        raise FileNotFoundError(f"Training config missing: {expected.config_path}")

    saved = Settings.from_json(expected.config_path)
    if not expected.orography_encoding and not saved.orography_encoding:
        if expected.orography_path != saved.orography_path:
            expected = replace(expected, orography_path=saved.orography_path)

    differences = expected.config_differences(saved, ignore=CONFIG_COMPARE_IGNORE)
    if differences:
        raise RuntimeError(
            f"Saved configuration differs from CONFIG: "
            f"{expected.config_path}: {differences}"
        )

    return expected
