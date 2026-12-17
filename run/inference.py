from typing import Literal

from pathlib import Path
from contextlib import nullcontext
from dataclasses import asdict

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gc

import numpy as np
import pandas as pd
import xarray as xr

import torch
from torch import nn
from torch.utils.data import DataLoader
import lightning as L

from earthml import (
    Settings,
    dataset_kwargs_from_settings,
    Normalize,
    MonthlyNormalize,
    XarrayDataset,
    make_train_test_datasets_for_leadtime,
    select_clim_for_time,
    build_net,
    get_experiment_configs,
)

from earthml.logging import (
    configure_logging,
    get_logger,
    logging_scope,
    get_execution_id,
    link_job_log,
)

from earthml.experiments import (
    LOG_EXTERNAL_LOGGERS,
    resolve_accelerator_and_device,
    make_net_kwargs,
    InferenceSettings,
    infer_standard_setting,
    test_predictions,
    load_normalizers,
    combine_predictions,
    consolidate_setting,
    ExperimentArtifacts,
    ParallelDimension,
    experiment_task_groups,
    select_task_group,
)

from earthml.base.settings import CONFIG_COMPARE_IGNORE
from earthml.experiments.execution import configure_runtime
from earthml.experiments.concurrency import configuration_scope
from earthml.experiments.artifacts import normalized_prediction_store

# from configs.weather import CONFIG
from configs.seasonal import CONFIG

logger = get_logger()

# =============================================================================
# Configuration
# =============================================================================

# Standard: reproduce the original train/val/test prediction and consolidation
# Custom: run the existing custom-window and feature-map workflow
INFERENCE_MODE: Literal["standard", "custom"] = "standard"

# -------------------
# Standard
# -------------------

# True: use exactly the configurations selected in CONFIG, then load their saved config.json
# False: select saved experiments with the filters below
USE_CONFIG = True

# Standard inference settings
STANDARD_INFERENCE = InferenceSettings(
    weights="best",
    force_inference=False,
    save_normalized_fields=False,
    torch_workers=0, # seasonal
    # torch_workers=4, # weather
    deterministic=False,
    cudnn_benchmark=False,
    channels_last=False,
    log_monthly=False,
)

# Empty: sequential. Otherwise partition tasks by these dimensions
PARALLEL_BY: tuple[ParallelDimension, ...] = (
    "leadtime",
    # "configuration",
)

CONSOLIDATE_ONLY = False
CONSOLIDATE_AFTER_INFERENCE = True

# -------------------
# Custom
# -------------------

# Seasonal
# EXP_NAME = "experiments"

# Weather
# EXP_NAME = "weather_atmo"
# EXP_NAME = "weather_atmo_target"
# EXP_NAME = "weather_atmo_architecture"
EXP_NAME = "weather_atmo_debug_separated"

EXPERIMENTS_ROOT = Path(
    f"/Users/jacopodallaglio/ML/training/seasonal/{EXP_NAME}"
    # f"/work/cmcc/jd19424/ML/MLBC/experiments/{EXP_NAME}"
)

VARIABLES = [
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

REGIONS = [
    # "ConUS",
    # "Europe",
    # "Pacific",
    "World",
    # None,
]

FILTERS = dict(
    net_name="SmaAt_UNet",
    target_mode="residual",
    # loss_name="GeoMaskedMSELoss",
    # train_subsamples=264,
    # normalization_input_mean="channel",
    # normalization_input_std="channel",
    # normalization_target_mean=0,
    # normalization_target_std="channel",
    # extra_suffix_folder="depth5_baseC64RR16_KS5_smaaunet",
    # extra_suffix_folder="baseC64RR8_smaaunet",
)

TIME_RANGE: tuple[str, str] | Literal[
    "train", "val", "test", "train_val", "full"
] = (
    "test"
    # ("2025-02-01T00:00:00", "2025-03-31T00:00:00")
)

CUSTOM_INFERENCE = InferenceSettings(
    weights="best",
    force_inference=True,  # Overwrite existing custom outputs.
    save_normalized_fields=True,
    torch_workers=0, # seasonal
    # torch_workers=4, # weather
    deterministic=False,
    cudnn_benchmark=False,
    channels_last=False,
    log_monthly=False,
)

# Optional per-leadtime checkpoint override
# Leave empty to use the selected experiment's best/last checkpoint
CHECKPOINT_OVERRIDES: dict[int | float, Path] = {
    # 12: Path("/path/to/custom.ckpt"),
}



# -----------------------------------------------------------------------------
# Save feature maps config
# -----------------------------------------------------------------------------

FEATURE_MAP_TIMES: list[str] | None = [
    # "2025-03-08T00:00:00", # B1 t2m 72h
    # "2025-02-22T00:00:00", # B2 t2m 72h
]

SAVE_FEATURE_MAPS = True
SAVE_KERNEL_WEIGHTS = True  # One snapshot per loaded checkpoint

# Automatic selection of initialization times, per experiment and lead time
# Manual FEATURE_MAP_TIMES are included regardless of these settings
FEATURE_MAP_BEST_N = 20
FEATURE_MAP_WORST_N = 20

# bias ranks by reduction in absolute spatial bias; scc ranks by increasing atitude-weighted spatial correlation
# All metrics use PHYSICAL units
FEATURE_MAP_RANK_METRIC: Literal["rmse", "mae", "mse", "bias", "scc"] = "rmse"


# =============================================================================
# Feature map collector class
# =============================================================================

class FeatureMapCollector:
    def __init__(self, model):
        self.model = model

        self.handles: list = []
        self.features: dict[str, torch.Tensor] = {}
        self.attention: dict[str, dict[str, torch.Tensor]] = {}
        self._channel_logits: dict[str, torch.Tensor] = {}

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    f"Expected tensor output from {name}, "
                    f"got {type(output)}"
                )

            self.features[name] = (
                output
                .detach()
                .float()
                .cpu()
            )

        return hook

    def register(self):
        # ------------------------------------------------------
        # Initial encoder block
        # ------------------------------------------------------
        self.handles.append(
            self.model.inc.register_forward_hook(
                self._make_hook("encoder_raw_0")
            )
        )

        # ------------------------------------------------------
        # Downsampling encoder blocks
        # ------------------------------------------------------
        for level, module in enumerate(
            self.model.downs,
            start=1,
        ):
            self.handles.append(
                module.register_forward_hook(
                    self._make_hook(
                        f"encoder_raw_{level}"
                    )
                )
            )

        # ------------------------------------------------------
        # Attention-filtered encoder representations
        # ------------------------------------------------------
        for level, module in enumerate(
            self.model.encoder_cbam
        ):
            self.handles.append(
                module.register_forward_hook(
                    self._make_hook(
                        f"encoder_cbam_{level}"
                    )
                )
            )

        # Capture the actual CBAM gates
        # ChannelAttention calls its shared MLP exactly twice: once for spatial average pooling and once for spatial maximum pooling
        # The sum of those logits is passed through sigmoid
        for level, cbam in enumerate(self.model.encoder_cbam):
            if not (hasattr(cbam, "channel_att") and hasattr(cbam, "spatial_att")):
                continue  # nn.Identity() when CBAM is disabled

            name = f"encoder_cbam_{level}"

            def mlp_hook(module, inputs, output, name=name):
                previous = self._channel_logits.pop(name, None)
                if previous is None:
                    self._channel_logits[name] = output.detach()
                else:
                    gate = torch.sigmoid(previous + output.detach())
                    self.attention.setdefault(name, {})["channel"] = (
                        gate.float().cpu()
                    )

            # SpatialAttention uses conv -> norm -> sigmoid
            # Recording the normalization output gives the exact pre-sigmoid mask
            def spatial_hook(module, inputs, output, name=name):
                self.attention.setdefault(name, {})["spatial"] = torch.sigmoid(output.detach()).float().cpu()

            self.handles.append(cbam.channel_att.MLP.register_forward_hook(mlp_hook))
            self.handles.append(cbam.spatial_att.norm.register_forward_hook(spatial_hook))

        # ------------------------------------------------------
        # Decoder blocks
        # ------------------------------------------------------
        for level, module in enumerate(
            self.model.ups
        ):
            self.handles.append(
                module.register_forward_hook(
                    self._make_hook(
                        f"decoder_{level}"
                    )
                )
            )

        # ------------------------------------------------------
        # Network output
        # ------------------------------------------------------
        self.handles.append(
            self.model.outc.register_forward_hook(
                self._make_hook("output")
            )
        )

    def clear(self):
        self.features.clear()
        self.attention.clear()
        self._channel_logits.clear()

    def remove(self):
        for handle in self.handles:
            handle.remove()

        self.handles.clear()


def save_convolution_kernels(
    model: nn.Module,
    output_file: Path,
) -> None:
    """Save spatial and pointwise convolution weights once per checkpoint.

    Parameter names preserve their actual position in the architecture;
    arrays retain their PyTorch convolution dimensions (out,in/groups,H,W).
    """
    weights = {
        name: parameter.detach().float().cpu().clone()
        for name, parameter in model.named_parameters()
        if name.endswith("weight") and parameter.ndim == 4
    }

    if not weights:
        raise RuntimeError("No 4D convolutional weights found")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": weights}, output_file)

    logger.info("Saved %d kernel tensors: %s", len(weights), output_file)


# =============================================================================
# Feature map generation utils
# =============================================================================

def get_sample_times(
    dataset: XarrayDataset,
) -> np.ndarray:
    time_dim = dataset.input_ds.earthml.guessed_dims.time

    if time_dim is None:
        raise ValueError(
            "Could not determine input time dimension."
        )

    init_times = dataset.input_ds[time_dim].values

    return np.repeat(
        init_times,
        dataset.samples_per_init,
    )


def target_sample_statistics(
    dataset: XarrayDataset,
    index: int,
    normalize_input: Normalize | MonthlyNormalize,
    normalize_target: Normalize | MonthlyNormalize,
) -> dict[str, torch.Tensor]:
    """Sample-level normalization kwargs, consistent with test_predictions"""

    kwargs = {}
    if not normalize_target.uses_sample_stats:
        return kwargs

    x = dataset.x[index:index + 1].detach().float().cpu()
    mask = dataset.x_mask[index:index + 1].detach().cpu()

    mean, std = normalize_input.resolve_sample_mean_or_std(x, mask=mask)

    included = normalize_input.included_channels
    if included is None:
        raise ValueError("Input normalizer has no included_channels")

    positions = {channel: pos for pos, channel in enumerate(included)}
    selected = [positions[i] for i in dataset.target_to_input_channel_indices()]

    if normalize_target.mean_spec == "sample":
        kwargs["mean"] = mean[:, selected][0]

    if normalize_target.std_spec == "sample":
        kwargs["std"] = std[:, selected][0]

    return kwargs


def sample_climatology(
    clim_ds: xr.Dataset | None,
    var: str,
    init_time,
    clim_period,
    shape: tuple[int, int, int],
    sample_within_init: int,
    samples_per_init: int,
) -> torch.Tensor:
    """Return climatology as (C,H,W), using the sample's initialization time"""

    if clim_ds is None:
        raise ValueError(f"Climatology missing for {var!r} and anomaly target mode")

    selected = select_clim_for_time(
        clim_ds,
        np.asarray([np.datetime64(init_time, "ns")]),
        clim_period,
    )[var]

    lat_dim = selected.earthml.guessed_dims.latitude
    lon_dim = selected.earthml.guessed_dims.longitude
    time_dim = selected.earthml.guessed_dims.time

    if time_dim is not None and time_dim in selected.dims:
        if selected.sizes[time_dim] != 1:
            raise ValueError("Expected exactly one climatology time")
        selected = selected.isel({time_dim: 0}, drop=True)

    # For a physical ensemble with one sample per member, use matching climatological realization
    if "realization" in selected.dims:
        if samples_per_init > 1 and selected.sizes["realization"] == samples_per_init:
            selected = selected.isel(realization=sample_within_init, drop=True)
        else:
            selected = selected.mean("realization", skipna=True)

    other = [d for d in selected.dims if d not in (lat_dim, lon_dim)]

    if other:
        raise ValueError(f"Unexpected climatology dimensions for {var}: {other}")

    arr = torch.as_tensor(
        selected.transpose(lat_dim, lon_dim).to_numpy().copy(),
        dtype=torch.float32,
    ).unsqueeze(0)

    try:
        return torch.broadcast_to(arr, shape).clone()
    except RuntimeError as exc:
        raise ValueError(
            f"Climatology shape {tuple(arr.shape)} incompatible with target {shape}"
        ) from exc


def physical_fields_for_sample(
    dataset: XarrayDataset,
    sample_index: int,
    prediction_normalized: torch.Tensor,
    normalize_input: Normalize | MonthlyNormalize,
    normalize_target: Normalize | MonthlyNormalize,
    s: Settings,
    init_time: np.datetime64 | pd.Timestamp,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
) -> tuple[
    torch.Tensor,  # Physical forecast
    torch.Tensor,  # Corrected forecast
    torch.Tensor,  # Physical analysis
    torch.Tensor,  # Normalized target-space baseline
]:
    """
    Return physical (forecast, corrected, analysis, target-space baseline).
    Matches the training target definitions and test_predictions reconstruction.
    The target-space baseline is also returned for the existing feature plots.
    """

    raw_target = dataset.y[sample_index].detach().float().cpu()
    raw_forecast = dataset.x[sample_index].detach().float().cpu()

    indices = list(dataset.target_to_input_channel_indices())

    fc = raw_forecast[indices]
    if fc.shape != raw_target.shape:
        raise ValueError(f"Forecast {fc.shape} and target {raw_target.shape} mismatch")

    kwargs = target_sample_statistics(dataset, sample_index, normalize_input, normalize_target)
    pred = normalize_target.inverse_tensor(
        prediction_normalized.detach().float().cpu(), **kwargs,
    ).detach().float().cpu()

    if s.target_mode in {"anomaly", "anomaly_residual", "anomaly_residual_realization"}:
        per_init_count = int(dataset.samples_per_init)

        member = sample_index % per_init_count
        shape = tuple(raw_target.shape)

        f_clim = sample_climatology(
            fc_clim, s.var_fc, init_time, s.clim_period,
            shape, member, per_init_count,
        )

        a_clim = sample_climatology(
            an_clim, s.var_an, init_time, s.clim_period,
            shape, member, per_init_count,
        )

    if s.target_mode == "analysis":
        baseline_t = fc
        baseline_phys, pred_phys, target_phys = fc, pred, raw_target

    elif s.target_mode in {"residual", "residual_realization"}:
        baseline_t = torch.zeros_like(raw_target)
        baseline_phys, pred_phys, target_phys = fc, fc + pred, fc + raw_target

    elif s.target_mode == "anomaly":
        baseline_t = fc + f_clim - a_clim
        baseline_phys = fc + f_clim
        pred_phys = pred + a_clim
        target_phys = raw_target + a_clim

    elif s.target_mode in {"anomaly_residual", "anomaly_residual_realization"}:
        baseline_t = f_clim - a_clim
        baseline_phys = fc + f_clim
        pred_phys = fc + a_clim + pred
        target_phys = fc + a_clim + raw_target

    else:
        raise ValueError(f"Unsupported target mode {s.target_mode!r}")

    baseline_norm = normalize_target(baseline_t, **kwargs).detach().float().cpu()

    return baseline_phys, pred_phys, target_phys, baseline_norm


def spatial_metric(field, reference, mask, latitudes, metric: str) -> float:
    field = field.float().cpu()
    reference = reference.float().cpu()
    valid = mask.bool().cpu() & torch.isfinite(field) & torch.isfinite(reference)

    weights = torch.cos(torch.deg2rad(latitudes.float().cpu())).clamp_min(0)[None, :, None]
    weights = torch.where(valid, weights, 0.0).expand_as(field)
    total = weights.sum()

    if not bool(total > 0):
        return float("nan")

    delta = torch.where(valid, field - reference, 0.0)
    bias = (weights * delta).sum() / total

    if metric == "bias":
        return float(bias.abs()) # Improvement means reduced bias magnitude
    if metric == "mae":
        return float((weights * delta.abs()).sum() / total)
    if metric == "mse":
        return float((weights * delta.square()).sum() / total)
    if metric == "rmse":
        return float(torch.sqrt((weights * delta.square()).sum() / total))
    if metric == "scc":
        # Area-weighted spatial pattern correlation, after subtracting each field's own spatial mean
        a = torch.where(valid, field, 0.0)
        b = torch.where(valid, reference, 0.0)

        ma = (weights * a).sum() / total
        mb = (weights * b).sum() / total

        ac = torch.where(valid, field - ma, 0.0)
        bc = torch.where(valid, reference - mb, 0.0)

        numerator = (weights * ac * bc).sum()
        denominator = torch.sqrt((weights * ac.square()).sum() *
                                 (weights * bc.square()).sum())
        if not bool(denominator > 1e-12):
            return float("nan")

        return float(numerator / denominator)

    raise ValueError(f"Unsupported FEATURE_MAP_RANK_METRIC: {metric!r}")


def select_feature_map_times(
    model: nn.Module,
    dataset: XarrayDataset,
    normalize_input: Normalize | MonthlyNormalize,
    normalize_target: Normalize | MonthlyNormalize,
    s: Settings,
    latitudes: torch.Tensor,
    device: torch.device,
    output_dir: Path,
    metric: Literal["rmse", "mae", "mse", "bias", "scc"],
    best_n: int,
    worst_n: int,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
) -> list[str]:
    """Rank forecast *initializations* by mean per-sample physical improvement"""

    if best_n < 0 or worst_n < 0:
        raise ValueError("Best/worst counts must be nonnegative")

    if best_n == 0 and worst_n == 0:
        return []

    if metric not in {"rmse", "mae", "mse", "bias", "scc"}:
        raise ValueError(f"Unknown comparison metric {metric!r}")

    times = pd.to_datetime(get_sample_times(dataset))
    if len(times) != len(dataset):
        raise ValueError("Sample/time mapping does not match dataset length")

    rows = []
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            for index in range(len(dataset)):
                x, _, _, _ = dataset[index]
                pred = model(x.unsqueeze(0).to(device))[0]

                baseline, corrected, analysis, _ = physical_fields_for_sample(
                    dataset,
                    index,
                    pred,
                    normalize_input,
                    normalize_target,
                    s,
                    times[index],
                    fc_clim,
                    an_clim,
                )

                mask = dataset.y_mask[index].detach().cpu().bool()
                before = spatial_metric(baseline, analysis, mask, latitudes, metric)
                after = spatial_metric(corrected, analysis, mask, latitudes, metric)
                improvement = after - before if metric == "scc" else before - after

                rows.append({
                    "init_time": pd.Timestamp(times[index]),
                    "sample_index": index,
                    f"{metric}_baseline": before,
                    f"{metric}_corrected": after,
                    f"{metric}_improvement": improvement,
                })
    finally:
        if was_training:
            model.train()

    scores = pd.DataFrame(rows).dropna(subset=[f"{metric}_improvement"])
    if scores.empty:
        raise RuntimeError("No valid samples for ranking")

    ranked = (
        scores.groupby("init_time", as_index=False)
        .agg(
            n_samples=("sample_index", "size"),
            **{key: (key, "mean") for key in (f"{metric}_baseline", f"{metric}_corrected", f"{metric}_improvement")}
        )
        .sort_values(f"{metric}_improvement", ascending=False)
        .reset_index(drop=True)
    )

    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["selection"] = ""

    best = ranked.head(best_n) if best_n else ranked.iloc[:0]
    remaining = ranked.loc[~ranked["init_time"].isin(best["init_time"])]
    worst = remaining.tail(worst_n) if worst_n else remaining.iloc[:0]

    ranked.loc[ranked["init_time"].isin(best["init_time"]), "selection"] = "best"
    ranked.loc[ranked["init_time"].isin(worst["init_time"]), "selection"] = "worst"

    output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_dir / "feature_map_performance_samples.csv", index=False)
    ranked.to_csv(output_dir / "feature_map_performance_ranking.csv", index=False)

    logger.print(f"Selected best/worst initializations by {metric} improvement (positive=better):")
    logger.print(ranked.loc[ranked["selection"] != "", ["init_time", "selection", f"{metric}_improvement"]].to_string(index=False))

    return [str(t) for t in ranked.loc[ranked["selection"] != "", "init_time"]]


def extract_feature_maps(
    model: nn.Module,
    dataset: XarrayDataset,
    normalize_input: Normalize | MonthlyNormalize,
    normalize_target: Normalize | MonthlyNormalize,
    wanted_times: list[str],
    output_dir: Path,
    device: torch.device,
    latitudes: torch.Tensor,
    s: Settings,
    fc_clim: xr.Dataset | None,
    an_clim: xr.Dataset | None,
) -> None:
    sample_times = get_sample_times(dataset)

    requested_times = pd.to_datetime(
        wanted_times
    ).to_numpy(dtype="datetime64[ns]")

    sample_times_ns = np.asarray(
        sample_times,
        dtype="datetime64[ns]",
    )

    collector = FeatureMapCollector(model)
    collector.register()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    was_training = model.training
    model.eval()

    try:
        for requested_time in requested_times:
            matching_indices = np.flatnonzero(sample_times_ns == requested_time)

            if matching_indices.size == 0:
                logger.warning("No test sample for %s", requested_time)
                continue

            for sample_within_init, sample_index in enumerate(
                matching_indices
            ):
                sample_index = int(sample_index)

                # Transformed input/target used by the network
                x, y, _, _ = dataset[sample_index]

                # Add target mask
                target_mask = dataset.y_mask[sample_index].detach().cpu().bool()

                _, _, _, baseline_target_norm = physical_fields_for_sample(
                    dataset=dataset,
                    sample_index=sample_index,
                    prediction_normalized=y, # unused for baseline calculation
                    normalize_input=normalize_input,
                    normalize_target=normalize_target,
                    s=s,
                    init_time=requested_time,
                    fc_clim=fc_clim,
                    an_clim=an_clim,
                )

                if x.ndim != 3:
                    raise ValueError(f"Expected input tensor (C,H,W), got {tuple(x.shape)}")

                collector.clear()

                x_batch = x.unsqueeze(0).to(device)

                with torch.inference_mode():
                    prediction = model(x_batch)

                # Remove batch dimension from everything
                features = {
                    name: value[0].clone()
                    for name, value
                    in collector.features.items()
                }

                attention = {
                    name: {kind: tensor[0].clone() for kind, tensor in maps.items()}
                    for name, maps in collector.attention.items()
                }

                # Validation
                if target_mask.shape != y.shape:
                    raise ValueError(
                        f"Target mask/target shape mismatch: "
                        f"{tuple(target_mask.shape)} != "
                        f"{tuple(y.shape)}"
                    )

                if latitudes.ndim != 1:
                    raise ValueError(
                        f"Expected latitudes (H,), "
                        f"got {tuple(latitudes.shape)}"
                    )

                if latitudes.shape[0] != y.shape[-2]:
                    raise ValueError(
                        f"Latitude count {latitudes.shape[0]} "
                        f"does not match target height {y.shape[-2]}"
                    )

                # Prepare payload
                payload = {
                    "sample_index": sample_index,
                    "sample_within_init": sample_within_init,
                    "init_time": str(pd.Timestamp(requested_time)),

                    "input": x.detach().float().cpu(),
                    "target": y.detach().float().cpu(),

                    "prediction": prediction[0].detach().float().cpu(),

                    "baseline_target_available": True,
                    "baseline_target_norm": baseline_target_norm.detach().float().cpu(),

                    "target_mask": target_mask,

                    "latitudes": latitudes.detach().float().cpu(),
                    "longitudes": torch.as_tensor(
                        dataset.target_ds[
                            dataset.target_ds.earthml.guessed_dims.longitude
                        ].values,
                        dtype=torch.float32,
                    ).cpu(),

                    "features": features,
                    "attention": attention,
                }

                time_label = pd.Timestamp(requested_time).strftime("%Y%m%dT%H%M%S")

                path = (
                    output_dir
                    / f"features_init_{time_label}_sample_{sample_within_init}.pt"
                )

                torch.save(
                    payload,
                    path,
                )

                logger.info("Saved feature maps: %s", path)

                for name, feature in features.items():
                    logger.debug(
                        f"  {name:20s} "
                        f"shape={tuple(feature.shape)} "
                        f"mean={feature.mean().item():+.4f} "
                        f"std={feature.std().item():.4f} "
                        f"min={feature.min().item():+.4f} "
                        f"max={feature.max().item():+.4f}"
                    )

    finally:
        collector.remove()

        if was_training:
            model.train()


def feature_spatial_coords(
    dataset: XarrayDataset,
    height: int,
    width: int,
):
    lat_dim = dataset.input_ds.earthml.guessed_dims.latitude
    lon_dim = dataset.input_ds.earthml.guessed_dims.longitude

    latitude = np.asarray(
        dataset.input_ds[lat_dim].values
    )

    longitude = np.asarray(
        dataset.input_ds[lon_dim].values
    )

    feature_latitude = np.linspace(
        latitude[0],
        latitude[-1],
        height,
    )

    feature_longitude = np.linspace(
        longitude[0],
        longitude[-1],
        width,
    )

    return (
        lat_dim,
        lon_dim,
        feature_latitude,
        feature_longitude,
    )

# =============================================================================
# Custom inference
# =============================================================================

def resolve_checkpoint(
    s: Settings,
    leadtime: int | float,
    options: InferenceSettings,
) -> Path:
    override = CHECKPOINT_OVERRIDES.get(leadtime)

    if override is not None:
        checkpoint = override
    else:
        exp_name = f"exp_{leadtime}_{s.leadtime_unit.value}"
        checkpoint = ExperimentArtifacts(s, exp_name).checkpoint(options.weights)

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    return checkpoint


def infer_setting(s: Settings, *, options: InferenceSettings = CUSTOM_INFERENCE) -> None:
    if s.neural_ensemble:
        raise NotImplementedError("Select one neural member/checkpoint explicitly for ensemble experiments")
    if s.regional_training:
        raise NotImplementedError("This inference script currently expects regional_training=False")
    if s.separate_training_by_init_period is not None:
        raise NotImplementedError("This inference script currently expects separate_training_by_init_period=None")

    configure_runtime(options)
    logger.info("Custom inference settings: %s", asdict(options))
    accelerator, device = resolve_accelerator_and_device()

    if accelerator == "gpu":
        torch.set_float32_matmul_precision("high")

    dataset_kwargs = dataset_kwargs_from_settings(s)

    if TIME_RANGE == "train":
        test_start, test_end = s.train_start, s.train_end
    elif TIME_RANGE == "val":
        test_start, test_end = s.val_start, s.val_end
    elif TIME_RANGE == "test":
        test_start, test_end = s.test_start, s.test_end
    elif TIME_RANGE == "train_val":
        test_start, test_end = s.train_start, s.val_end
    elif TIME_RANGE == "full":
        test_start, test_end = s.train_start, s.test_end
    elif isinstance(TIME_RANGE, tuple):
        test_start, test_end = TIME_RANGE
    else:
        raise ValueError(f"Invalid TIME_RANGE={TIME_RANGE!r}")

    output_dir = (
        s.exp_dir
        / "inference"
        / f"{test_start}_{test_end}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_output = output_dir / "test_corrected.zarr"
    combined_normalized_output = output_dir / "test_normalized.zarr"

    required_outputs = [combined_output]
    if options.save_normalized_fields:
        required_outputs.append(combined_normalized_output)

    if all(path.exists() for path in required_outputs) and not options.force_inference:
        logger.print(
            f"Skipping {s.output_name}: "
            f"{combined_output} already exists."
        )
        return

    prediction_paths: list[tuple[int | float, Path]] = []
    normalized_paths: list[tuple[int | float, Path]] = []

    for leadtime in s.leadtimes:

        logger.print("=" * 80)
        logger.print(
            f"{s.output_name}: "
            f"leadtime={leadtime} {s.leadtime_unit}"
        )
        logger.print(f"test period: {test_start} -> {test_end}")

        explicit_split = s.split_strategy == "explicit"
        train_end = (
            s.train_end
            if explicit_split
            else s.val_end
        )

        # Construct exactly the input channels used during training
        forecast_vars = [s.var_fc, *s.extra_input_variables]
        if len(forecast_vars) != len(set(forecast_vars)):
            raise ValueError("Duplicate forecast input variables")

        orography_ds = (
            xr.open_zarr(s.orography_path)
            if s.orography_encoding and s.orography_path is not None
            else None
        )

        datasets = make_train_test_datasets_for_leadtime(
            forecast_ds_path=[s.input_fc, *s.extra_input_fc],
            analysis_ds_path=s.input_an,
            leadtime=leadtime,
            leadtime_unit=s.leadtime_unit,
            lead_period_offset=s.lead_period_offset,
            train_start=s.train_start,
            train_end=train_end,
            val_start=s.val_start if explicit_split else None,
            val_end=s.val_end if explicit_split else None,
            test_start=test_start,
            test_end=test_end,
            target_mode=s.target_mode,
            clim_period=s.clim_period,
            forecast_vars=forecast_vars,
            analysis_vars=[s.var_an],
            region=s.region,
            dataset_kwargs=dataset_kwargs,
            temporal_evolution_encoding=s.temporal_evolution_encoding,
            climatology_encoding=s.climatology_encoding,
            climatology_error_encoding=s.climatology_error_encoding,
            seasonal_encoding=s.seasonal_encoding and s.channel_representation != "init_period",
            ensemble_encoding=s.ensemble_encoding,
            spatial_encoding=s.spatial_encoding,
            orography_encoding=s.orography_encoding,
            orography_ds=orography_ds,
            input_realization_avg=s.input_realization_avg,
            interpolate_analysis=s.interpolate_analysis,
            materialize=False,
            separate_training_by_init_period=None,
            defer_dataset_creation=False,
            compute_climatologies=options.save_normalized_fields,
        )

        train_dataset = datasets["train"]
        test_dataset = datasets["test"]

        if not isinstance(train_dataset, XarrayDataset):
            raise TypeError("Expected XarrayDataset for training data")
        if not isinstance(test_dataset, XarrayDataset):
            raise TypeError("Expected XarrayDataset for test data")

        normalize_input, normalize_target = load_normalizers(
            s,
            f"exp_{leadtime}_{s.leadtime_unit.value}",
            member=None,
        )

        train_dataset.sample_target_mean = s.sample_target_mean
        train_dataset.sample_target_std = s.sample_target_std
        test_dataset.sample_target_mean = "input"
        test_dataset.sample_target_std = "input"

        train_dataset.transform_x = normalize_input
        train_dataset.transform_y = normalize_target

        test_dataset.transform_x = normalize_input
        test_dataset.transform_y = normalize_target

        # Calculate latitudes for loss, net and metrics
        lat_dim = train_dataset.target_ds.earthml.guessed_dims.latitude
        latitudes = torch.as_tensor(
            train_dataset.target_ds[lat_dim].values,
            dtype=torch.float32,
        )

        net_kwargs = make_net_kwargs(
            s,
            train_dataset,
            s.region_name,
            latitudes=latitudes,
        )

        checkpoint = resolve_checkpoint(
            s,
            leadtime,
            options,
        )

        logger.info("weights: %s", checkpoint)

        template_model = build_net(
            name=s.net_name,
            **net_kwargs,
        )

        model = type(template_model).load_from_checkpoint(
            checkpoint,
            strict=True,
            **net_kwargs,
        ).to(device)

        del template_model
        model.channels_last = options.channels_last and device.type == "cuda"
        if model.channels_last:
            model = model.to(memory_format=torch.channels_last)

        # Save learned convolutional kernels once, not once per sample
        if SAVE_KERNEL_WEIGHTS:
            save_convolution_kernels(
                model,
                output_dir / "feature_maps" / f"leadtime_{leadtime}" / "kernels.pt",
            )

        # Save selected feature maps, using manual and/or automatically ranked times.
        if SAVE_FEATURE_MAPS:
            feature_output_dir = (
                output_dir
                / "feature_maps"
                / f"leadtime_{leadtime}"
            )
            wanted_times = list(FEATURE_MAP_TIMES or [])

            if FEATURE_MAP_BEST_N or FEATURE_MAP_WORST_N:
                wanted_times.extend(select_feature_map_times(
                    model=model,
                    dataset=test_dataset,
                    normalize_input=normalize_input,
                    normalize_target=normalize_target,
                    s=s,
                    latitudes=latitudes,
                    device=device,
                    output_dir=feature_output_dir,
                    metric=FEATURE_MAP_RANK_METRIC,
                    best_n=FEATURE_MAP_BEST_N,
                    worst_n=FEATURE_MAP_WORST_N,
                    fc_clim=datasets["x_clim"],
                    an_clim=datasets["y_clim"],
                ))
            wanted_times = list(dict.fromkeys(str(pd.Timestamp(t)) for t in wanted_times))

            if wanted_times:
                extract_feature_maps(
                    model=model,
                    dataset=test_dataset,
                    normalize_input=normalize_input,
                    normalize_target=normalize_target,
                    wanted_times=wanted_times,
                    output_dir=feature_output_dir,
                    device=device,
                    latitudes=latitudes,
                    s=s,
                    fc_clim=datasets["x_clim"],
                    an_clim=datasets["y_clim"],
                )

        dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            # batch_size=s.batch_size,
            num_workers=options.torch_workers,
            shuffle=False,
            pin_memory=(accelerator == "gpu"),
            persistent_workers=False,
        )

        trainer = L.Trainer(
            accelerator=accelerator,
            devices=1,
            precision=s.trainer_precision,
            deterministic=options.deterministic,
            benchmark=options.cudnn_benchmark and not options.deterministic,
            logger=False,
            enable_checkpointing=False,
        )

        lead_output = (
            output_dir
            / f"test_corrected_{leadtime}_{s.leadtime_unit}.zarr"
        )

        normalized_lead_output = normalized_prediction_store(lead_output)

        if options.force_inference:
            import shutil
            for path in (lead_output, normalized_lead_output):
                if path.exists():
                    shutil.rmtree(path)

        test_predictions(
            test_trainer=trainer,
            s=s,
            model=model,
            dataset=test_dataset,
            normalize_input=normalize_input,
            normalize_target=normalize_target,
            dataloader=dataloader,
            preds_store=lead_output,
            fc_clim=datasets["x_clim"],
            an_clim=datasets["y_clim"],
            save_normalized=options.save_normalized_fields,
            log_monthly=options.log_monthly,
            latitudes=latitudes,
        )

        prediction_paths.append(
            (leadtime, lead_output)
        )

        if options.save_normalized_fields:
            if not normalized_lead_output.exists():
                raise FileNotFoundError(
                    f"Normalized inference output missing: {normalized_lead_output}"
                )
            normalized_paths.append((leadtime, normalized_lead_output))

        trainer.strategy.teardown()

        for ds in (
            orography_ds,
            train_dataset.input_ds,
            train_dataset.target_ds,
            test_dataset.input_ds,
            test_dataset.target_ds,
            *( (datasets["val"].input_ds, datasets["val"].target_ds) if datasets["val"] is not None else () ),
            datasets["x_clim"],
            datasets["y_clim"],
        ):
            if ds is not None:
                try:
                    ds.close()
                except Exception:
                    pass

        del trainer
        del model
        del dataloader
        del train_dataset
        del test_dataset
        del normalize_input
        del normalize_target
        del datasets

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            torch.mps.empty_cache()

    if combined_output.exists() and options.force_inference:
        import shutil
        shutil.rmtree(combined_output)

    combine_predictions(
        prediction_paths,
        combined_output,
    )

    if options.save_normalized_fields:
        if combined_normalized_output.exists() and options.force_inference:
            import shutil
            shutil.rmtree(combined_normalized_output)

        combine_predictions(
            normalized_paths,
            combined_normalized_output,
        )


def main() -> None:
    logger = configure_logging()

    use_config = INFERENCE_MODE == "standard" and USE_CONFIG
    root = CONFIG.root if use_config else EXPERIMENTS_ROOT
    log_dir = root / "logs"

    raw_index = os.environ.get("MLBC_TASK_GROUP")
    list_groups = os.environ.get("MLBC_LIST_TASK_GROUPS") == "1"
    grouped = bool(PARALLEL_BY) or raw_index is not None or list_groups
    if grouped and (INFERENCE_MODE != "standard" or CONSOLIDATE_ONLY):
        raise ValueError("Task grouping is only supported for standard inference, not consolidation-only or custom inference")
    if grouped and not list_groups and CONSOLIDATE_AFTER_INFERENCE:
        raise ValueError("Grouped inference requires CONSOLIDATE_AFTER_INFERENCE=False")

    scope = (
        nullcontext()
        if list_groups
        else logging_scope(
            logger,
            log_dir,
            name="inference_application",
            cumulative=False,
            capture_streams=True,
            external_loggers=LOG_EXTERNAL_LOGGERS,
        )
    )
    with scope:
        if not list_groups:
            logger.info("Execution: %s", get_execution_id())
            job_log = link_job_log(log_dir)
            if job_log is not None:
                logger.info("Job log: %s", job_log)

        if use_config:
            candidates = list(CONFIG.iter_settings())
        else:
            candidates = list(get_experiment_configs(
                root, var_fc=set(VARIABLES), region_name=set(REGIONS), **FILTERS,
            ))
        if not candidates:
            raise RuntimeError("No matching experiments found")

        if grouped:
            if not use_config:
                candidates.sort(key=lambda s: str(s.exp_dir.resolve()))
            groups = experiment_task_groups(candidates, PARALLEL_BY)
            if list_groups:
                logger.info("Parallel dimensions: %s", PARALLEL_BY)
                for group in groups:
                    logger.info("Group %d: %s (%d tasks)", group.index, group.key, len(group.tasks))
                    for task in group.tasks:
                        logger.info("  %s / %s / member=%s", task.settings.output_name, task.spec.name, task.member)
                logger.info("Total groups: %d", len(groups))
                return
            group = select_task_group(groups, int(raw_index) if raw_index is not None else None)
            selected = list(group.iter_configurations())
            logger.info("Selected group %d/%d: %s (%d tasks)", group.index, len(groups), group.key, len(group.tasks))
        else:
            selected = [(s, None) for s in candidates]

        settings = []
        for expected, task_keys in selected:
            if use_config:
                if not expected.config_path.is_file():
                    raise FileNotFoundError(f"Training config missing: {expected.config_path}")

                saved = Settings.from_json(expected.config_path)

                differences = expected.config_differences(saved, ignore=CONFIG_COMPARE_IGNORE)
                if differences:
                    raise RuntimeError(
                        f"Saved configuration differs from CONFIG: "
                        f"{expected.config_path}: {differences}"
                    )
                settings.append((saved, task_keys))
            else:
                settings.append((expected, task_keys))

        logger.print(f"Found {len(settings)} matching experiment(s).")

        if INFERENCE_MODE == "standard":
            for s, task_keys in settings:
                if CONSOLIDATE_ONLY:
                    consolidate_setting(s, options=STANDARD_INFERENCE)
                else:
                    infer_standard_setting(
                        s,
                        options=STANDARD_INFERENCE,
                        consolidate=CONSOLIDATE_AFTER_INFERENCE,
                        task_keys=task_keys,
                    )
        elif INFERENCE_MODE == "custom":
            for s, _ in settings:
                with logging_scope(
                    logger,
                    s.exp_dir / "logs",
                    name="custom_inference",
                    cumulative=False,
                    capture_streams=True,
                    external_loggers=LOG_EXTERNAL_LOGGERS,
                ):
                    with configuration_scope(s, exclusive=True):
                        infer_setting(s, options=CUSTOM_INFERENCE)
        else:
            raise ValueError(f"Unsupported INFERENCE_MODE={INFERENCE_MODE!r}")


if __name__ == "__main__":
    main()
