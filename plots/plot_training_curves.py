from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from selection import (
    COMMON_PLOT_DIR,
    configure_matplotlib,
    get_selection,
)

configure_matplotlib()

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from earthml import Settings
from earthml.experiments import (
    ExperimentArtifacts,
    experiment_members,
    experiment_specs,
    read_tensorboard_scalars,
)
from earthml.plots import safe_label

from matplotlib.axes import Axes

# ==========================================================
# Plot generation
# ==========================================================

PLOT_INDIVIDUAL_EXPERIMENTS = True
PLOT_EXPERIMENT_COMPARISON = True
PLOT_TRAIN = True
PLOT_VALIDATION = True
PLOT_LEARNING_RATE = True
PLOT_BEST_EPOCH = True
PLOT_GENERALIZATION_GAP = False
PLOT_LOSS_COMPONENTS = False
PLOT_TRAIN_STEPS = False

REGENERATE_PLOTS = True
SAVE_CSV = True

# ==========================================================
# Selection and metrics
# ==========================================================

LEADTIMES: list[int | float] | None = None

METRICS = (
    "loss",
    "rmse",
    "mae",
    "bias",
    "std_ratio",
    "tcc",
    "physical_rmse",
    "physical_mae",
)

METRIC_LABELS = {
    "loss": "Loss",
    "rmse": "RMSE (normalized)",
    "mae": "MAE (normalized)",
    "bias": "Bias (normalized)",
    "std_ratio": "Standard deviation ratio",
    "tcc": "Temporal correlation",
    "physical_rmse": "RMSE (physical units)",
    "physical_mae": "MAE (physical units)",
    "lr": "Learning rate",
    "loss_step": "Training step loss",
}

# ==========================================================
# Curve representation
# ==========================================================

X_AXIS: Literal["epoch", "step", "wall_time"] = "epoch"

TRAIN_VALIDATION_LAYOUT: Literal[
    "combined",
    "separate",
    "twin",
] = "twin"

NORMALIZE_CURVES = False
SMOOTHING_WINDOW: int | None = None
LOG_LEARNING_RATE = True

# Relative changes are meaningful for positive error metrics only.
RELATIVE_METRICS = {"loss", "rmse", "mae", "physical_rmse", "physical_mae"}

# ==========================================================
# Comparison settings
# ==========================================================

COMPARISON_NAME: str | None = None
COMPARISON_LABELS: list[str] | None = None
COMPARISON_LABEL_USE_INDEX = True

COMPARISON_LABEL_FIELDS = {
    "net_name": "net",
    "loss_name": "loss",
    "target_mode": "target",
    "climatology_encoding": "clim",
    "climatology_error_encoding": "clim-err",
    "temporal_evolution_encoding": "temp",
    "seasonal_encoding": "seasonal",
    "ensemble_encoding": "ensemble",
    "spatial_encoding": "spatial",
    "orography_encoding": "oro",
    "normalization_input_mean": "input mean",
    "normalization_input_std": "input std",
    "normalization_target_mean": "target mean",
    "normalization_target_std": "target std",
    "smaatunet_kwargs": "SmaAtUNet",
    "convnext_kwargs": "ConvNeXt",
    "weight_decay": "WD",
    "init_learning_rate": "LR",
    "seed": "seed",
    "extra_suffix_folder": "extra",
}

# ==========================================================
# Figure settings
# ==========================================================

PLOT_LEGEND = True
PLOT_LEGEND_SEPARATE = True

DPI = 300
FIGSIZE = (12, 8)

LINEWIDTH = 1.5
LEGEND_SIZE = 10
LEGEND_NCOL = 2

TRAIN_COLOR = "tab:blue"
VALIDATION_COLOR = "tab:orange"

GRID_ALPHA = 0.2

# ==========================================================
# Training history
# ==========================================================

@dataclass
class TrainingHistory:
    settings: Settings
    name: str
    suffix: str
    label: str
    description: str
    leadtime: int | float
    region_name: str
    init_period: int | None
    scalars: pd.DataFrame

    @property
    def run_name(self) -> str:
        return f"{self.name}{self.suffix}"

    @property
    def group_key(self) -> tuple:
        # Do not mix variables, regions, initialization periods or lead units.
        return (
            self.settings.var_fc,
            self.settings.region_name,
            self.region_name,
            self.settings.leadtime_unit.value,
            self.leadtime,
            self.init_period,
        )

    @property
    def output_dir(self) -> Path:
        return self.settings.plot_dir / "training_curves" / self.run_name

    def curve(self, tag: str) -> pd.DataFrame:
        data = self.scalars.loc[
            self.scalars["metric"].eq(tag)
        ].copy()

        return data.sort_values("step")

    @property
    def comparison_label(self) -> str:
        if COMPARISON_LABEL_USE_INDEX:
            return f"{self.label}{self.suffix}: {self.description}"

        return f"{self.label}{self.suffix}"


# ==========================================================
# Experiment labels and loading
# ==========================================================

def get_labels(settings: Sequence[Settings]) -> tuple[list[str], list[str]]:
    if COMPARISON_LABELS is not None:
        descriptions = list(COMPARISON_LABELS)

        if len(descriptions) != len(settings):
            raise ValueError("Number of experiments and labels differ")

    else:
        fields = {
            name: short
            for name, short in COMPARISON_LABEL_FIELDS.items()
            if len({repr(getattr(s, name, None)) for s in settings}) > 1
        }

        descriptions = []

        for s in settings:
            parts = [
                f"{short}={getattr(s, name, None)}"
                for name, short in fields.items()
            ]

            descriptions.append(
                ", ".join(parts) or s.exp_dir.name
            )

    labels = (
        [str(i) for i in range(1, len(settings) + 1)]
        if COMPARISON_LABEL_USE_INDEX
        else descriptions
    )

    if len(set(labels)) != len(labels):
        raise ValueError("Comparison labels are not unique")

    return labels, descriptions


def load_histories(
    settings: Sequence[Settings],
    labels: Sequence[str],
    descriptions: Sequence[str],
) -> list[TrainingHistory]:
    histories = []

    for s, label, description in zip(
        settings,
        labels,
        descriptions,
        strict=True,
    ):
        for spec in experiment_specs(s):
            if LEADTIMES is not None and spec.leadtime not in LEADTIMES:
                continue

            for member in experiment_members(s):
                artifacts = ExperimentArtifacts(s, spec.name, member)
                path = artifacts.tensorboard_dir

                if not path.is_dir() or not any(path.glob("events.out.tfevents.*")):
                    print(f"Missing TensorBoard history: {path}")
                    continue

                scalars = read_tensorboard_scalars(path)

                if scalars.empty:
                    print(f"Empty TensorBoard history: {path}")
                    continue

                history = TrainingHistory(
                    settings=s,
                    name=spec.name,
                    suffix=artifacts.suffix,
                    label=label,
                    description=description,
                    leadtime=spec.leadtime,
                    region_name=spec.region_name,
                    init_period=spec.init_period,
                    scalars=scalars,
                )

                histories.append(history)
                print(f"[{label}] {history.run_name}: {len(scalars)} scalar records")

    return histories

# ==========================================================
# Curve preparation
# ==========================================================

def metric_tags(metric: str) -> tuple[str | None, str | None]:
    if metric == "lr":
        return "lr", None

    if metric == "loss_step":
        return "train_loss_step", None

    if metric == "loss":
        return "train_loss_epoch", "val_loss"

    if metric.startswith("physical_"):
        return None, f"val_{metric}"

    return f"train_{metric}", f"val_{metric}"


def selected_metrics(histories: Sequence[TrainingHistory]) -> list[str]:
    metrics = list(METRICS)

    if PLOT_LEARNING_RATE:
        metrics.append("lr")

    if PLOT_TRAIN_STEPS:
        metrics.append("loss_step")

    if PLOT_LOSS_COMPONENTS:
        known = {
            tag
            for metric in (*METRIC_LABELS, *METRICS)
            for tag in metric_tags(metric)
            if tag is not None
        }

        for history in histories:
            for tag in history.scalars["metric"].unique():
                if tag in known or tag.endswith("_step"):
                    continue

                if tag.startswith("train_"):
                    metrics.append(tag.removeprefix("train_"))
                elif tag.startswith("val_"):
                    metrics.append(tag.removeprefix("val_"))

    return list(dict.fromkeys(metrics))


def x_values(history: TrainingHistory, data: pd.DataFrame, metric: str) -> pd.Series:
    if X_AXIS == "wall_time":
        start = history.scalars["wall_time"].min()
        return (data["wall_time"] - start) / 3600

    if X_AXIS == "step" or metric == "loss_step":
        return data["step"]

    return data["epoch"] + 1


def x_label(metric: str) -> str:
    if X_AXIS == "wall_time":
        return "Elapsed wall time [h]"

    if X_AXIS == "step" or metric == "loss_step":
        return "Global step"

    return "Epoch"


def relative_curve(metric: str) -> bool:
    return NORMALIZE_CURVES and metric in RELATIVE_METRICS


def transform_values(data: pd.Series, metric: str) -> pd.Series:
    values = data.astype(float).copy()

    if relative_curve(metric):
        first = values.iloc[0]

        if not np.isfinite(first) or first <= 0:
            return values * np.nan

        values = 100 * (values - first) / first

    if SMOOTHING_WINDOW is not None:
        values = values.rolling(
            SMOOTHING_WINDOW,
            min_periods=1,
        ).mean()

    return values


def available_curves(history: TrainingHistory, metric: str) -> dict[str, pd.DataFrame]:
    train_tag, val_tag = metric_tags(metric)
    curves = {}

    for stage, tag, enabled in (
        ("Training", train_tag, PLOT_TRAIN or metric in {"lr", "loss_step"}),
        ("Validation", val_tag, PLOT_VALIDATION),
    ):
        if tag is None or not enabled:
            continue

        data = history.curve(tag)
        data["x"] = x_values(history, data, metric)
        data = data.loc[np.isfinite(data["x"]) & np.isfinite(data["value"])].copy()

        if data.empty:
            continue

        data["y"] = transform_values(data["value"], metric)
        data = data.loc[np.isfinite(data["y"])].copy()

        if not data.empty:
            curves[stage] = data

    return curves

# ==========================================================
# Figure helpers
# ==========================================================

def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if REGENERATE_PLOTS or not path.exists():
        fig.savefig(path, dpi=DPI, bbox_inches="tight")

    plt.close(fig)


def add_legend(
    axes: Sequence[Axes],
    path: Path,
    *,
    legend_ax: Axes,
) -> None:
    """Add a combined legend or save it as a separate figure"""

    if not PLOT_LEGEND:
        return

    # Collect unique entries across all axes.
    entries = {}

    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()

        for handle, label in zip(
            handles,
            labels,
            strict=True,
        ):
            entries.setdefault(label, handle)

    if not entries:
        return

    handles = list(entries.values())
    labels = list(entries.keys())

    # ----------------------------------------------------------
    # Separate legend figure
    # ----------------------------------------------------------

    if PLOT_LEGEND_SEPARATE:
        legend_path = path.with_name(
            f"{path.stem}_legend.png"
        )

        n_rows = (
            len(handles) + LEGEND_NCOL - 1
        ) // LEGEND_NCOL

        legend_fig = plt.figure(
            figsize=(
                FIGSIZE[0],
                max(1.2, 0.38 * n_rows),
            )
        )

        legend_fig.legend(
            handles,
            labels,
            loc="center",
            frameon=False,
            fontsize=LEGEND_SIZE,
            ncol=LEGEND_NCOL,
        )

        save_figure(
            legend_fig,
            legend_path,
        )

    # ----------------------------------------------------------
    # Embedded legend
    # ----------------------------------------------------------

    else:
        legend_ax.legend(
            handles,
            labels,
            fontsize=LEGEND_SIZE,
            ncol=LEGEND_NCOL,
        )


def format_axis(
    ax: Axes,
    metric: str,
) -> None:
    label = METRIC_LABELS.get(
        metric,
        metric.replace("_", " "),
    )

    if relative_curve(metric):
        label += " — change [%]"
        ax.axhline(
            0,
            color="0.5",
            linewidth=0.7,
            alpha=0.5,
        )

    ax.set_ylabel(label)
    ax.set_xlabel(x_label(metric))
    ax.grid(alpha=GRID_ALPHA)

    if metric == "lr" and LOG_LEARNING_RATE:
        ax.set_yscale("log")


def plot_best_monitor(ax: Axes, history: TrainingHistory, metric: str, color) -> None:
    # Only mark the actual checkpoint monitor, not an arbitrary metric
    if not PLOT_BEST_EPOCH:
        return

    monitor = history.settings.validation_monitor_key
    _, val_tag = metric_tags(metric)

    if monitor != val_tag:
        return

    data = history.curve(monitor)
    data = data.loc[np.isfinite(data["value"])].copy()

    if data.empty:
        return

    best = (
        data["value"].idxmax()
        if history.settings.validation_monitor_mode == "max"
        else data["value"].idxmin()
    )

    x = x_values(history, data.loc[[best]], metric).iloc[0]

    if np.isfinite(x):
        ax.axvline(x, color=color, linestyle=":", linewidth=1, alpha=0.7)


def plot_curves(
    histories: Sequence[TrainingHistory],
    metric: str,
    path: Path,
    *,
    title: str,
    colors: dict[str, object] | None = None,
) -> None:
    legend_path = path.with_name(
        f"{path.stem}_legend.png"
    )

    legend_required = (
        PLOT_LEGEND
        and PLOT_LEGEND_SEPARATE
    )

    if (
        not REGENERATE_PLOTS
        and path.exists()
        and (
            not legend_required
            or legend_path.exists()
        )
    ):
        return

    entries = [
        (history, available_curves(history, metric))
        for history in histories
    ]

    stages = [
        stage
        for stage in ("Training", "Validation")
        if any(stage in curves for _, curves in entries)
    ]

    if not stages:
        return

    # ----------------------------------------------------------
    # Figure layout
    # ----------------------------------------------------------

    separate = (
        TRAIN_VALIDATION_LAYOUT == "separate"
        and len(stages) > 1
    )

    twin = (
        TRAIN_VALIDATION_LAYOUT == "twin"
        and len(stages) > 1
    )

    n_axes = len(stages) if separate else 1

    fig, axes = plt.subplots(
        n_axes,
        1,
        figsize=(FIGSIZE[0], FIGSIZE[1] * n_axes),
        squeeze=False,
        sharex=True,
    )

    primary_ax = axes[0, 0]
    secondary_ax = (
        primary_ax.twinx()
        if twin
        else None
    )

    stage_axes = {}

    for i, stage in enumerate(stages):

        if separate:
            stage_axes[stage] = axes[i, 0]

        elif twin and stage == "Validation":
            stage_axes[stage] = secondary_ax

        else:
            stage_axes[stage] = primary_ax

    # ----------------------------------------------------------
    # Plot curves
    # ----------------------------------------------------------

    for history, curves in entries:
        for stage, data in curves.items():

            ax = stage_axes[stage]

            color = (
                colors[history.label]
                if colors is not None
                else TRAIN_COLOR
                if stage == "Training"
                else VALIDATION_COLOR
            )

            label = (
                history.comparison_label
                if colors is not None
                else stage
            )

            if (
                colors is not None
                and not separate
                and len(stages) > 1
            ):
                label += f" — {stage}"

            ax.plot(
                data["x"],
                data["y"],
                color=color,
                label=label,
                linewidth=LINEWIDTH,
                linestyle=(
                    "--"
                    if stage == "Validation" and not separate
                    else "-"
                ),
            )

            if stage == "Validation":
                plot_best_monitor(
                    ax,
                    history,
                    metric,
                    color,
                )

    # ----------------------------------------------------------
    # Axis formatting
    # ----------------------------------------------------------

    if twin:
        format_axis(primary_ax, metric)
        format_axis(secondary_ax, metric)

        primary_ax.set_ylabel(
            f"Training — {primary_ax.get_ylabel()}"
        )

        secondary_ax.set_ylabel(
            f"Validation — {secondary_ax.get_ylabel()}"
        )

        secondary_ax.grid(False)
        secondary_ax.set_xlabel("")

        # Color the axes for individual experiments.
        # Comparison plots retain neutral axes because
        # colors identify experiments rather than stages.
        if colors is None:
            primary_ax.yaxis.label.set_color(TRAIN_COLOR)
            primary_ax.tick_params(
                axis="y",
                colors=TRAIN_COLOR,
            )
            primary_ax.spines["left"].set_color(TRAIN_COLOR)

            secondary_ax.yaxis.label.set_color(VALIDATION_COLOR)
            secondary_ax.tick_params(
                axis="y",
                colors=VALIDATION_COLOR,
            )
            secondary_ax.spines["right"].set_color(VALIDATION_COLOR)

    else:
        for i, ax in enumerate(axes[:, 0]):
            format_axis(ax, metric)

            if separate:
                ax.set_title(stages[i])

    # ----------------------------------------------------------
    # Legend
    # ----------------------------------------------------------

    add_legend(
        list(dict.fromkeys(stage_axes.values())),
        path,
        legend_ax=(
            secondary_ax
            if secondary_ax is not None
            else primary_ax
        ),
    )

    # ----------------------------------------------------------
    # Save figure
    # ----------------------------------------------------------

    fig.suptitle(title)
    fig.tight_layout()

    save_figure(fig, path)

# ==========================================================
# Generalization gap and exports
# ==========================================================

def plot_generalization_gap(
    history: TrainingHistory,
    metric: str,
) -> None:
    if metric not in {"loss", "rmse", "mae"}:
        return

    train_tag, val_tag = metric_tags(metric)
    train = history.curve(train_tag)
    val = history.curve(val_tag)

    # Align completed epoch records, not arbitrary step-level samples.
    train = train.dropna(subset=["epoch"]).drop_duplicates("epoch", keep="last")
    val = val.dropna(subset=["epoch"]).drop_duplicates("epoch", keep="last")
    data = val.merge(train[["epoch", "value"]], on="epoch", suffixes=("_val", "_train"))

    if data.empty:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = x_values(history, data, metric)
    ax.plot(x, data["value_val"] - data["value_train"], linewidth=LINEWIDTH)
    ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    ax.set_xlabel(x_label(metric))
    ax.set_ylabel(f"Validation − training {metric}")
    ax.set_title(history.run_name)
    ax.grid(alpha=GRID_ALPHA)
    fig.tight_layout()
    save_figure(fig, history.output_dir / f"{metric}_gap_{X_AXIS}.png")


def export_history(history: TrainingHistory) -> None:
    history.output_dir.mkdir(parents=True, exist_ok=True)
    history.scalars.to_csv(history.output_dir / "scalars.csv", index=False)

# ==========================================================
# Plot generation
# ==========================================================

def plot_individual(histories: Sequence[TrainingHistory]) -> None:
    for history in histories:
        for metric in selected_metrics([history]):
            plot_curves(
                [history],
                metric,
                history.output_dir / figure_name(metric),
                title=history.run_name,
            )

            if PLOT_GENERALIZATION_GAP:
                plot_generalization_gap(history, metric)


def figure_name(metric: str) -> str:
    mode = (
        "relative"
        if relative_curve(metric)
        else "absolute"
    )

    layout = TRAIN_VALIDATION_LAYOUT

    smoothing = (
        f"_smooth{SMOOTHING_WINDOW}"
        if SMOOTHING_WINDOW
        else ""
    )

    return (
        f"{safe_label(metric)}_"
        f"{X_AXIS}_{mode}_{layout}{smoothing}.png"
    )


def plot_comparisons(
    histories: Sequence[TrainingHistory],
    labels: Sequence[str],
    output_dir: Path,
) -> None:
    groups = defaultdict(list)

    for history in histories:
        groups[history.group_key].append(history)

    cmap = plt.get_cmap("tab20").resampled(len(labels))
    colors = {label: cmap(i) for i, label in enumerate(labels)}

    for key, group in groups.items():
        if len({history.label for history in group}) < 2:
            continue

        var, region, subregion, unit, leadtime, period = key
        name = f"{var}_{region}_{subregion}_{leadtime}_{unit}"

        if period is not None:
            name += f"_init_{period}"

        group_dir = output_dir / safe_label(name)

        for metric in selected_metrics(group):
            # Different objectives do not have directly comparable losses.
            if metric in {"loss", "loss_step"} and len({h.settings.loss_name for h in group}) > 1:
                print(f"Skipping {metric} comparison for different loss functions: {name}")
                continue

            plot_curves(
                group,
                metric,
                group_dir / figure_name(metric),
                title=name,
                colors=colors,
            )

# ==========================================================
# Main
# ==========================================================

def main() -> None:
    if SMOOTHING_WINDOW is not None and SMOOTHING_WINDOW < 1:
        raise ValueError("SMOOTHING_WINDOW must be positive")

    root, settings = get_selection()

    if not settings:
        print("No experiments selected")
        return

    labels, descriptions = get_labels(settings)

    histories = load_histories(
        settings,
        labels,
        descriptions,
    )

    if not histories:
        print("No TensorBoard scalar histories found")
        return

    if SAVE_CSV:
        for history in histories:
            export_history(history)

    if PLOT_INDIVIDUAL_EXPERIMENTS:
        plot_individual(histories)

    if PLOT_EXPERIMENT_COMPARISON:
        name = COMPARISON_NAME or Path(root).name
        output_dir = COMMON_PLOT_DIR / "training_curves" / safe_label(name)
        output_dir.mkdir(parents=True, exist_ok=True)

        label_table = pd.DataFrame({
            "label": labels,
            "description": descriptions,
            "experiment": [str(s.exp_dir) for s in settings],
        })
        label_table.to_csv(output_dir / "experiment_labels.csv", index=False)
        print(label_table.to_string(index=False))

        plot_comparisons(histories, labels, output_dir)

    print("Training curve plotting completed")


if __name__ == "__main__":
    main()
