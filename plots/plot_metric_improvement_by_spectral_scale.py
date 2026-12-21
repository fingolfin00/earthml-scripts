import json
from pathlib import Path
from typing import Literal

from selection import configure_matplotlib, get_selection

configure_matplotlib()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from earthml import FieldName, Settings, select_leadtimes
from earthml.plots import safe_label
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize as MPLNormalize

# ============================================================================
# Configuration
# ============================================================================

# None -> all experiment leadtimes
LEADTIMES: list[int] | None = None
# LEADTIMES = [72]

# Must match the split used by the radial-spectrum script.
PLOT_SPLIT: Literal["train", "val", "test"] = "test"

# Must match the optional spatial subset used when generating the spectra.
LAT_RANGE: tuple[float, float] | None = None
LON_RANGE: tuple[float, float] | None = None

# Example:
# LAT_RANGE = (30, 45)
# LON_RANGE = (-108, -90)

# ----------------------------------------------------------------------------
# Spectral field / channel
# ----------------------------------------------------------------------------

# None discovers a unique completed configuration under the selected region.
# If several exist, copy the relative configuration path printed in the error.
SOURCE_CONFIGURATION: str | None = None
# SOURCE_CONFIGURATION = (
#     "reconstructed_baseline_neural_None_sample_None/"
#     "bins_30_mean_removed_1_hann_1_normalized_1_threshold_0.5/"
#     "performance_rmse_..."
# )

SPECTRAL_FIELD: FieldName = "ideal_correction"
CHANNEL = 0  # Saved channel coordinate, not positional index

SPECTRAL_FIELD_LABELS = {
    "input": "NN input",
    "baseline": "Reference baseline",
    "target": "NN target",
    "corrected": "NN prediction",
    "input_error": "Baseline error",
    "corrected_error": "Corrected error",
    "ideal_correction": "Ideal correction",
    "correction": "Applied correction",
    "input_squared_error": "Baseline squared error",
    "corrected_squared_error": "Corrected squared error",
    "squared_error_improvement": "Squared error change",
}

# ----------------------------------------------------------------------------
# Characteristic spectral scale
# ----------------------------------------------------------------------------

ScaleMetrics = Literal[
    "peak_wavenumber",
    "power_weighted_wavenumber",
]

SCALE_METRICS: tuple[ScaleMetrics, ...] = (
    # "peak_wavenumber",
    "power_weighted_wavenumber",
)

SCALE_METRIC_LABELS = {
    "peak_wavenumber": "Peak normalized radial wavenumber",
    "power_weighted_wavenumber": "Power-weighted normalized radial wavenumber",
}

# ----------------------------------------------------------------------------
# Plot appearance
# ----------------------------------------------------------------------------

PLOT_FIGSIZE = (14, 6)
PLOT_CMAP = "jet"
DPI = 250

WAVENUMBER_COLOR_RANGE: tuple[float, float] | None = None # infer from the data
# WAVENUMBER_COLOR_RANGE: tuple[float, float] | None = (0.0, 1.0) # fixed scale

# Draw points on top of the filled metric-improvement curve, colored with the
# exact characteristic wavenumber of each initialization
PLOT_COLORED_POINTS = True
POINT_SIZE = 18

REGENERATE_PLOTS = True

# ============================================================================
# Input CSVs
# ============================================================================

def resolve_source_dir(s: Settings, leadtime: int) -> Path:
    """Resolve one completed plot_spectra.py configuration without guessing."""
    root = (
        s.plot_dir
        / "normalized"
        / "radial_spectra"
        / PLOT_SPLIT
        / f"leadtime_{safe_label(leadtime)}"
        / f"lat_{safe_label(LAT_RANGE)}_lon_{safe_label(LON_RANGE)}"
    )

    def completed(path: Path) -> bool:
        return all(
            (path / filename).is_file()
            for filename in (
                "spectra_config.json",
                "radial_power_spectra_by_time.csv",
                "metric_improvement.csv",
            )
        )

    if SOURCE_CONFIGURATION is not None:
        relative = Path(SOURCE_CONFIGURATION)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("SOURCE_CONFIGURATION must be relative to the spectral region directory.")
        path = root / relative
        if not completed(path):
            raise FileNotFoundError(f"Incomplete spectral configuration: {path}")
        return path

    candidates = sorted(
        path.parent for path in root.glob("*/*/performance_*/spectra_config.json")
        if completed(path.parent)
    )
    if not candidates:
        raise FileNotFoundError(
            f"No completed spectral configuration in {root}. "
            "Run plot_spectra.py with COMPUTE_PERFORMANCE=True first."
        )
    if len(candidates) != 1:
        options = "\n".join(f"  {path.relative_to(root)}" for path in candidates)
        raise ValueError(
            f"Multiple spectral configurations in {root}. "
            f"Set SOURCE_CONFIGURATION to one of:\n{options}"
        )
    return candidates[0]


def load_spectral_and_metric_data(
    s: Settings,
    leadtime: int,
) -> tuple[pd.DataFrame, pd.DataFrame, Path, str]:
    """Read time-aggregated spectra and physical performance from one run."""
    source_dir = resolve_source_dir(s, leadtime)
    metadata = json.loads((source_dir / "spectra_config.json").read_text(encoding="utf-8"))
    metric_name = metadata.get("performance_metric")
    improvement_unit = metadata.get("performance_improvement_unit")
    if not metric_name or not improvement_unit:
        raise ValueError(f"Missing performance metadata in {source_dir}")
    if metadata.get("performance_baseline") != "physical_fc_ensemble_mean":
        raise ValueError(f"Unexpected performance baseline in {source_dir}")
    spectra = pd.read_csv(source_dir / "radial_power_spectra_by_time.csv", parse_dates=["time"])
    metric = pd.read_csv(source_dir / "metric_improvement.csv", parse_dates=["time"])
    for frame, required in (
        (spectra, {"time", "field", "channel", "wavenumber", "power", "split", "leadtime"}),
        (metric, {"time", "metric_improvement"}),
    ):
        missing = required - set(frame.columns)
        if missing or frame.empty:
            raise ValueError(f"Empty or incomplete CSV in {source_dir}: missing {sorted(missing)}")
        if frame["time"].isna().any():
            raise ValueError(f"Invalid timestamps in {source_dir}")
    if set(spectra["split"]) != {PLOT_SPLIT} or set(spectra["leadtime"]) != {leadtime}:
        raise ValueError(f"Unexpected split or leadtime in {source_dir}")
    if metric["time"].duplicated().any():
        raise ValueError(f"Duplicate performance timestamps in {source_dir}")
    if spectra.duplicated(["time", "field", "channel", "wavenumber"]).any():
        raise ValueError(f"Duplicate spectral bins in {source_dir}; use the by-time CSV")
    return spectra, metric, source_dir, f"{metric_name.upper()} improvement ({improvement_unit})"

# ============================================================================
# Characteristic spatial scale
# ============================================================================

def summarize_characteristic_wavenumbers(
    spectra: pd.DataFrame,
    *,
    field_name: str,
    channel: int,
) -> pd.DataFrame:
    """
    Calculate characteristic wavenumbers for each initialization time.

    peak_wavenumber:
        Wavenumber of the radial bin with maximum power.

    power_weighted_wavenumber:
        Spectral centroid sum(k P(k)) / sum(P(k)).
    """

    selected = spectra[
        (spectra["field"] == field_name)
        & (spectra["channel"] == channel)
    ].copy()

    if selected.empty:
        available_fields = sorted(
            spectra["field"].dropna().astype(str).unique()
        )
        available_channels = sorted(
            int(x)
            for x in spectra.loc[
                spectra["field"] == field_name,
                "channel",
            ].dropna().unique()
        )

        raise ValueError(
            f"No spectra found for field={field_name!r}, channel={channel}. "
            f"Available fields={available_fields}; "
            f"channels for this field={available_channels}."
        )

    rows: list[dict] = []

    for time, group in selected.groupby("time", sort=True):
        k = pd.to_numeric(
            group["wavenumber"],
            errors="coerce",
        ).to_numpy(dtype=float)

        power = pd.to_numeric(
            group["power"],
            errors="coerce",
        ).to_numpy(dtype=float)

        valid = np.isfinite(k) & np.isfinite(power) & (power >= 0)
        k = k[valid]
        power = power[valid]

        if k.size == 0 or np.sum(power) <= 0:
            rows.append({
                "time": pd.Timestamp(time),
                "peak_wavenumber": np.nan,
                "peak_power": np.nan,
                "power_weighted_wavenumber": np.nan,
                "total_spectral_power": np.nan,
            })
            continue

        peak_index = int(np.argmax(power))
        peak_wavenumber = float(k[peak_index])
        peak_power = float(power[peak_index])

        total_power = float(np.sum(power))
        if np.isfinite(total_power) and total_power > 0:
            centroid = float(
                np.sum(k * power) / total_power
            )
        else:
            centroid = np.nan

        rows.append({
            "time": pd.Timestamp(time),
            "peak_wavenumber": peak_wavenumber,
            "peak_power": peak_power,
            "power_weighted_wavenumber": centroid,
            "total_spectral_power": total_power,
        })

    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def merge_metric_and_spectral_scale(
    metric: pd.DataFrame,
    characteristic: pd.DataFrame,
) -> pd.DataFrame:
    """Align performance and spectral-scale diagnostics by initialization time."""

    metric = (
        metric[["time", "metric_improvement"]]
        .sort_values("time")
    )

    characteristic = (
        characteristic
        .sort_values("time")
    )

    merged = metric.merge(
        characteristic,
        on="time",
        how="inner",
        validate="one_to_one",
    )

    merged = merged.replace([np.inf, -np.inf], np.nan)

    if merged.empty:
        raise ValueError(
            "Metric-improvement and spectral-scale CSVs have no overlapping times."
        )

    return merged.sort_values("time").reset_index(drop=True)

# ============================================================================
# Plotting
# ============================================================================

def color_normalization(
    values: np.ndarray,
) -> MPLNormalize:
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        raise ValueError("No finite characteristic wavenumbers available for plotting.")

    if WAVENUMBER_COLOR_RANGE is None:
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
    else:
        vmin, vmax = (
            float(WAVENUMBER_COLOR_RANGE[0]),
            float(WAVENUMBER_COLOR_RANGE[1]),
        )

    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError(
            f"Invalid wavenumber color range: {(vmin, vmax)}"
        )

    if vmax <= vmin:
        center = 0.5 * (vmin + vmax)
        vmin = center - 0.5
        vmax = center + 0.5

    return MPLNormalize(vmin=vmin, vmax=vmax)


def plot_metric_improvement_by_scale(
    df: pd.DataFrame,
    *,
    s: Settings,
    leadtime: int,
    scale_metric: ScaleMetrics,
    output_path: Path,
    performance_label: str,
) -> None:
    """
    Plot metric improvement with the area to zero colored by spectral scale.

    Each interval between neighboring initialization times is filled with the
    color corresponding to the mean characteristic wavenumber of its endpoints.
    Individual points are optionally overlaid using their exact timestep value.
    """

    plot_df = (
        df[["time", "metric_improvement", scale_metric]]
        .dropna()
        .sort_values("time")
        .reset_index(drop=True)
    )

    if len(plot_df) < 2:
        raise ValueError(
            f"Need at least two finite timesteps to plot {scale_metric}, "
            f"got {len(plot_df)}."
        )

    times = pd.to_datetime(plot_df["time"])
    improvement = plot_df["metric_improvement"].to_numpy(dtype=float)
    characteristic_k = plot_df[scale_metric].to_numpy(dtype=float)

    norm = color_normalization(characteristic_k)
    cmap = plt.get_cmap(PLOT_CMAP)

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    try:

        # Fill one trapezoid per neighboring pair. Using the mean endpoint
        # wavenumber gives each interval one representative spectral-scale color.
        for index in range(len(plot_df) - 1):
            x = times.iloc[index:index + 2]
            y = improvement[index:index + 2]

            interval_k = float(
                np.nanmean(characteristic_k[index:index + 2])
            )

            ax.fill_between(
                x,
                0.0,
                y,
                color=cmap(norm(interval_k)),
                linewidth=0,
                alpha=0.95,
                zorder=1,
            )

        # Metric-improvement envelope.
        ax.plot(
            times,
            improvement,
            color="black",
            linewidth=1.1,
            zorder=3,
        )

        if PLOT_COLORED_POINTS:
            ax.scatter(
                times,
                improvement,
                c=characteristic_k,
                cmap=cmap,
                norm=norm,
                s=POINT_SIZE,
                edgecolors="black",
                linewidths=0.25,
                zorder=4,
            )

        ax.axhline(
            0.0,
            color="black",
            linewidth=0.8,
            alpha=0.8,
            zorder=2,
        )

        lead_unit = getattr(
            s.leadtime_unit,
            "value",
            s.leadtime_unit,
        )

        field_label = SPECTRAL_FIELD_LABELS.get(
            SPECTRAL_FIELD,
            SPECTRAL_FIELD,
        )

        ax.set_xlabel("Initialization time")
        ax.set_ylabel(performance_label)
        ax.set_title(
            f"Metric improvement colored by spectral scale of {field_label}"
            f" · channel {CHANNEL} · lead {leadtime} {lead_unit}"
        )

        sm = ScalarMappable(
            norm=norm,
            cmap=cmap,
        )
        sm.set_array([])

        cbar = fig.colorbar(
            sm,
            ax=ax,
            pad=0.015,
        )
        cbar.set_label(SCALE_METRIC_LABELS[scale_metric])

        fig.autofmt_xdate()
        fig.tight_layout()

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            output_path,
            dpi=DPI,
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)


def plot_metric_improvement_vs_spectral_scale(
    df: pd.DataFrame,
    *,
    s: Settings,
    leadtime: int,
    scale_metric: ScaleMetrics,
    output_path: Path,
    performance_label: str,
) -> None:
    """
    Scatter metric improvement against characteristic spectral scale.

    Each point corresponds to one initialization time.
    """

    plot_df = (
        df[
            [
                "time",
                "metric_improvement",
                scale_metric,
            ]
        ]
        .dropna()
        .sort_values("time")
        .reset_index(drop=True)
    )

    if len(plot_df) < 2:
        raise ValueError(
            f"Need at least two finite timesteps to plot "
            f"metric improvement vs {scale_metric}, "
            f"got {len(plot_df)}."
        )

    x = plot_df[scale_metric].to_numpy(dtype=float)
    y = plot_df["metric_improvement"].to_numpy(dtype=float)

    # ----------------------------------------------------------
    # Correlations
    # ----------------------------------------------------------

    pearson_r = float(
        plot_df[scale_metric].corr(
            plot_df["metric_improvement"],
            method="pearson",
        )
    )

    spearman_r = float(
        plot_df[scale_metric].corr(
            plot_df["metric_improvement"],
            method="spearman",
        )
    )

    # ----------------------------------------------------------
    # Plot
    # ----------------------------------------------------------

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    try:

        ax.scatter(
            x,
            y,
            s=POINT_SIZE,
            edgecolors="black",
            linewidths=0.25,
            alpha=0.8,
            zorder=3,
        )

        ax.axhline(
            0.0,
            color="black",
            linewidth=0.8,
            alpha=0.8,
            zorder=1,
        )

        # Linear least-squares trend.
        if np.unique(x).size >= 2:
            slope, intercept = np.polyfit(x, y, deg=1)

            x_line = np.linspace(
                np.min(x),
                np.max(x),
                200,
            )

            ax.plot(
                x_line,
                slope * x_line + intercept,
                color="black",
                linewidth=1.2,
                linestyle="--",
                zorder=2,
            )

        # ----------------------------------------------------------
        # Labels
        # ----------------------------------------------------------

        lead_unit = getattr(
            s.leadtime_unit,
            "value",
            s.leadtime_unit,
        )

        field_label = SPECTRAL_FIELD_LABELS.get(
            SPECTRAL_FIELD,
            SPECTRAL_FIELD,
        )

        ax.set_xlabel(
            SCALE_METRIC_LABELS[scale_metric]
        )
        ax.set_ylabel(performance_label)

        ax.set_title(
            f"Metric improvement vs spectral scale of {field_label}"
            f" · channel {CHANNEL}"
            f" · lead {leadtime} {lead_unit}\n"
            f"Pearson r = {pearson_r:.3f}"
            f" · Spearman ρ = {spearman_r:.3f}"
        )

        fig.tight_layout()

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            output_path,
            dpi=DPI,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

# ============================================================================
# One experiment / leadtime
# ============================================================================

def process_leadtime(
    s: Settings,
    leadtime: int,
) -> None:
    print("=" * 80)
    print(
        f"{s.output_name}: leadtime={leadtime} "
        f"{getattr(s.leadtime_unit, 'value', s.leadtime_unit)}"
    )

    spectra, metric, source_dir, performance_label = load_spectral_and_metric_data(
        s,
        leadtime,
    )

    characteristic = summarize_characteristic_wavenumbers(
        spectra,
        field_name=SPECTRAL_FIELD,
        channel=CHANNEL,
    )

    merged = merge_metric_and_spectral_scale(
        metric,
        characteristic,
    )

    output_dir = (
        source_dir
        / "metric_improvement_by_spectral_scale"
        / SPECTRAL_FIELD
        / f"channel_{CHANNEL}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    merged_path = output_dir / "metric_improvement_spectral_scale.csv"
    merged.to_csv(
        merged_path,
        index=False,
    )
    print(f"Saving merged diagnostics {merged_path}")

    for scale_metric in SCALE_METRICS:
        if scale_metric not in SCALE_METRIC_LABELS:
            raise ValueError(
                f"Unsupported scale metric: {scale_metric!r}"
            )

        # ------------------------------------------------------
        # Timeseries colored by spectral scale
        # ------------------------------------------------------

        output_path = (
            output_dir
            / f"{scale_metric}.png"
        )

        if REGENERATE_PLOTS or not output_path.exists():
            print(f"Saving {scale_metric} plot {output_path}")

            plot_metric_improvement_by_scale(
                merged,
                s=s,
                leadtime=leadtime,
                scale_metric=scale_metric,
                output_path=output_path,
                performance_label=performance_label,
            )

        # ------------------------------------------------------
        # Metric improvement vs spectral scale scatter
        # ------------------------------------------------------

        scatter_path = (
            output_dir
            / f"scatter_metric_improvement_vs_{scale_metric}.png"
        )

        if REGENERATE_PLOTS or not scatter_path.exists():
            print(
                f"Saving metric/spectral scatter {scatter_path}"
            )

            plot_metric_improvement_vs_spectral_scale(
                merged,
                s=s,
                leadtime=leadtime,
                scale_metric=scale_metric,
                output_path=scatter_path,
                performance_label=performance_label,
            )

# ============================================================================
# Main
# ============================================================================

def main() -> None:
    if SPECTRAL_FIELD not in SPECTRAL_FIELD_LABELS:
        raise ValueError(f"Unsupported spectral field: {SPECTRAL_FIELD!r}")
    if not SCALE_METRICS or set(SCALE_METRICS) - SCALE_METRIC_LABELS.keys():
        raise ValueError("Select valid SCALE_METRICS.")
    if WAVENUMBER_COLOR_RANGE is not None:
        low, high = WAVENUMBER_COLOR_RANGE
        if not (0 <= low < high <= 1):
            raise ValueError("WAVENUMBER_COLOR_RANGE must be increasing within [0, 1].")
    _, settings = get_selection()
    for s in settings:
        for leadtime in select_leadtimes(s, wanted_leadtimes=LEADTIMES):
            process_leadtime(s, leadtime)


if __name__ == "__main__":
    main()
