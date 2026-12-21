"""
Reusable grid-relative radial spectral diagnostics and Fourier filtering.

These are normalized FFT-mode diagnostics, not physical isotropic PSDs in
inverse kilometres. No experiment configuration or plotting imports are used.
The batched path retains float32 and zero empty bins; the single-field path
retains float64 and NaN empty bins from the original normalized_spectra script.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from tqdm.auto import tqdm


def make_spectral_geometry(
    height: int,
    width: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Precompute quantities that depend only on grid geometry.

    Returns
    -------
    window
        2-D Hann window, shape (H, W).

    radial_k
        Normalized radial wavenumber for the full FFT grid,
        shape (H, W), ranging from 0 to 1.

    nonzero
        Boolean mask excluding the zero-wavenumber mode.
    """
    if height < 1 or width < 1:
        raise ValueError("Spatial grid dimensions must be positive.")

    window_y = torch.hann_window(
        height,
        periodic=False,
        dtype=dtype,
        device=device,
    )

    window_x = torch.hann_window(
        width,
        periodic=False,
        dtype=dtype,
        device=device,
    )

    window = (
        window_y[:, None]
        * window_x[None, :]
    )

    ky = torch.fft.fftfreq(
        height,
        dtype=dtype,
        device=device,
    )

    kx = torch.fft.fftfreq(
        width,
        dtype=dtype,
        device=device,
    )

    radial_k = torch.sqrt(
        ky[:, None] ** 2
        + kx[None, :] ** 2
    )

    k_max = radial_k.max()

    if (
        not torch.isfinite(k_max)
        or k_max <= 0
    ):
        raise ValueError(
            "Could not construct normalized radial "
            "wavenumber grid."
        )

    radial_k = radial_k / k_max

    nonzero = radial_k > 0

    return (
        window,
        radial_k,
        nonzero,
    )

def _spectral_power_batch(
    fields: torch.Tensor,
    *,
    window: torch.Tensor,
    nonzero: torch.Tensor,
    remove_spatial_mean: bool = True,
    apply_hann_window: bool = True,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return non-DC FFT power for (batch, latitude, longitude) fields."""
    if fields.ndim != 3:
        raise ValueError("Expected (batch, height, width) fields.")
    valid = torch.isfinite(fields)
    if mask is not None:
        if mask.shape != fields.shape:
            raise ValueError("Field and mask shapes differ.")
        valid = valid & mask.to(device=fields.device, dtype=torch.bool)

    valid_count = valid.sum(dim=(-2, -1))
    if remove_spatial_mean:
        field_sum = torch.where(valid, fields, torch.zeros_like(fields)).sum(
            dim=(-2, -1),
        )
        means = field_sum / valid_count.clamp_min(1)
        fields = fields - means[:, None, None]

    fields = torch.where(valid, fields, torch.zeros_like(fields))
    if apply_hann_window:
        fields = fields * window[None, :, :]

    fft = torch.fft.fft2(fields, dim=(-2, -1))
    power_full = fft.real.square() + fft.imag.square()
    power = power_full.reshape(fields.shape[0], -1)[:, nonzero.reshape(-1)]
    return power, valid_count


def spectral_power_modes(
    field: torch.Tensor,
    mask: torch.Tensor,
    *,
    remove_spatial_mean: bool = True,
    apply_hann_window: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return nonzero normalized radial modes and raw FFT power (float64)."""
    if field.ndim != 2 or mask.shape != field.shape:
        raise ValueError("Expected matching two-dimensional field and mask.")
    field = field.double()
    valid = mask.to(device=field.device, dtype=torch.bool) & torch.isfinite(field)
    if not valid.any() or field.numel() < 2:
        empty = field.new_empty(0)
        return empty, empty

    window, radial_k, nonzero = make_spectral_geometry(
        *field.shape,
        dtype=field.dtype,
        device=field.device,
    )
    power, _ = _spectral_power_batch(
        field[None],
        window=window,
        nonzero=nonzero,
        mask=valid[None],
        remove_spatial_mean=remove_spatial_mean,
        apply_hann_window=apply_hann_window,
    )
    return radial_k[nonzero], power[0]


def radial_power_spectrum(
    field: torch.Tensor,
    mask: torch.Tensor,
    *,
    n_bins: int,
    remove_spatial_mean: bool = True,
    apply_hann_window: bool = True,
    normalize_power: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return bin centers and power; bins without FFT modes remain NaN.

    By default power is a fraction of total non-DC power, not a physical PSD.
    """

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    radial_k, power = spectral_power_modes(
        field, mask,
        remove_spatial_mean=remove_spatial_mean,
        apply_hann_window=apply_hann_window,
    )

    if power.numel() == 0:
        return (
            np.full(n_bins, np.nan, dtype=float),
            np.full(n_bins, np.nan, dtype=float),
        )

    total_power = power.sum()

    if not torch.isfinite(total_power) or total_power <= 0:
        return (
            np.full(n_bins, np.nan, dtype=float),
            np.full(n_bins, np.nan, dtype=float),
        )

    edges = torch.linspace(
        0.0,
        1.0,
        n_bins + 1,
        dtype=radial_k.dtype,
        device=radial_k.device,
    )

    centers = 0.5 * (edges[:-1] + edges[1:])

    spectrum = torch.full_like(centers, torch.nan)

    for index in range(n_bins):
        if index == n_bins - 1:
            in_bin = (
                (radial_k >= edges[index])
                & (radial_k <= edges[index + 1])
            )
        else:
            in_bin = (
                (radial_k >= edges[index])
                & (radial_k < edges[index + 1])
            )
        if not in_bin.any():
            continue
        bin_power = power[in_bin].sum()
        spectrum[index] = (
            bin_power / total_power
            if normalize_power
            else bin_power
        )

    return (
        centers.detach().cpu().numpy(),
        spectrum.detach().cpu().numpy(),
    )

def radial_power_spectrum_dataarray(
    field: xr.DataArray,
    *,
    n_bins: int,
    remove_spatial_mean: bool = True,
    apply_hann_window: bool = True,
    normalize_power: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(field.values, dtype=float)

    if values.ndim != 2:
        raise ValueError(
            f"Expected 2-D field, got shape={values.shape}"
        )

    valid = np.isfinite(values)

    tensor = torch.as_tensor(
        np.nan_to_num(values, nan=0.0),
        dtype=torch.float64,
    )
    mask = torch.as_tensor(valid, dtype=torch.bool)

    return radial_power_spectrum(
        tensor,
        mask,
        n_bins=n_bins,
        remove_spatial_mean=remove_spatial_mean,
        apply_hann_window=apply_hann_window,
        normalize_power=normalize_power,
    )

def diagnostic_spatial_dims(
    da: xr.DataArray,
    template_ds: xr.Dataset,
) -> tuple[list[str], str]:
    """Return spatial dimensions and the time dimension for diagnostics."""
    latitude_dim = template_ds.earthml.guessed_dims.latitude
    longitude_dim = template_ds.earthml.guessed_dims.longitude
    time_dim = template_ds.earthml.guessed_dims.time

    if latitude_dim is None or latitude_dim not in da.dims:
        raise ValueError("Could not determine latitude dimension.")
    if longitude_dim is None or longitude_dim not in da.dims:
        raise ValueError("Could not determine longitude dimension.")
    if time_dim is None or time_dim not in da.dims:
        raise ValueError("Could not determine time dimension.")

    return [latitude_dim, longitude_dim], time_dim

def collect_spectral_diagnostics(
    da: xr.DataArray,
    field_name: str,
    *,
    template_ds: xr.Dataset | None = None,
    spatial_dims: Sequence[str] | None = None,
    time_dim: str | None = None,
    leadtime: int,
    n_bins: int,
    high_frequency_threshold: float,
    collect_radial_spectrum: bool,
    batch_size: int = 32,
    remove_spatial_mean: bool = True,
    apply_hann_window: bool = True,
    show_progress: bool = True,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Calculate scalar spectral diagnostics and radial spectra
    using batched I/O and batched FFTs.

    One FFT per timestep, but timesteps are processed together
    to avoid repeated small xarray/Zarr reads.
    """
    if not 0.0 < high_frequency_threshold < 1.0:
        raise ValueError(
            "high_frequency_threshold must be "
            "strictly between 0 and 1."
        )

    if batch_size < 1 or n_bins < 2:
        raise ValueError("batch_size must be positive and n_bins must be at least 2.")

    if spatial_dims is None or time_dim is None:
        if template_ds is None:
            raise ValueError("Specify spatial_dims and time_dim, or template_ds.")
        guessed_spatial, guessed_time = diagnostic_spatial_dims(da, template_ds)
        spatial_dims = guessed_spatial if spatial_dims is None else spatial_dims
        time_dim = guessed_time if time_dim is None else time_dim
    if len(spatial_dims) != 2 or len({time_dim, *spatial_dims}) != 3:
        raise ValueError("Expected two distinct spatial dimensions and a time dimension.")
    if not {time_dim, *spatial_dims}.issubset(da.dims):
        raise ValueError("Specified time/spatial dimensions are missing from the field.")

    extra_dims = [
        dim
        for dim in da.dims
        if dim not in {
            time_dim,
            *spatial_dims,
        }
    ]

    for dim in extra_dims:
        if da.sizes[dim] != 1:
            raise ValueError(
                f"Unexpected non-singleton dimension {dim!r} "
                f"with size {da.sizes[dim]} in spectral diagnostic."
            )

        da = da.squeeze(
            dim,
            drop=True,
        )

    da = da.transpose(
        time_dim,
        *spatial_dims,
    )

    n_times = da.sizes[time_dim]
    height = da.sizes[spatial_dims[0]]
    width = da.sizes[spatial_dims[1]]

    times = pd.to_datetime(
        da[time_dim].values
    )

    # ------------------------------------------------------------
    # Geometry: calculated once
    # ------------------------------------------------------------

    window, radial_k_grid, nonzero = make_spectral_geometry(
        height,
        width,
        dtype=torch.float32,
        device="cpu",
    )

    radial_k = radial_k_grid[nonzero]

    # Spectral masks calculated once
    high_mask = (
        radial_k
        >= high_frequency_threshold
    )
    low_mask = ~high_mask

    # ------------------------------------------------------------
    # Radial-bin mapping: calculated once
    # ------------------------------------------------------------

    if collect_radial_spectrum:
        bin_index = torch.floor(
            radial_k * n_bins
        ).long()

        bin_index = torch.clamp(
            bin_index,
            min=0,
            max=n_bins - 1,
        )

        wavenumber_centers = (
            (
                torch.arange(
                    n_bins,
                    dtype=torch.float32,
                )
                + 0.5
            )
            / n_bins
        ).numpy()

    scalar_frames = []
    spectral_frames = []

    # ------------------------------------------------------------
    # Process multiple timesteps at once
    # ------------------------------------------------------------

    batch_starts = range(
        0,
        n_times,
        batch_size,
    )

    for start in tqdm(
        batch_starts,
        total=(
            n_times + batch_size - 1
        ) // batch_size,
        desc=f"{field_name}: spectra",
        unit="batch",
        dynamic_ncols=True,
        disable=not show_progress,
    ):
        stop = min(
            start + batch_size,
            n_times,
        )

        # one xarray/Zarr read for the entire batch
        block_values = np.asarray(
            da.isel(
                {
                    time_dim: slice(
                        start,
                        stop,
                    )
                }
            ).values,
            dtype=np.float32,
        )

        fields = torch.from_numpy(
            block_values
        )

        batch_count = stop - start
        power, valid_count = _spectral_power_batch(
            fields,
            window=window,
            nonzero=nonzero,
            remove_spatial_mean=remove_spatial_mean,
            apply_hann_window=apply_hann_window,
        )

        total_power = power.sum(
            dim=1
        )

        good = (
            torch.isfinite(total_power)
            & (total_power > 0)
            & (valid_count > 0)
        )

        # --------------------------------------------------------
        # Scalar spectral quantities
        # --------------------------------------------------------

        spectral_centroid = torch.full(
            (batch_count,),
            torch.nan,
            dtype=torch.float32,
        )

        low_fraction = torch.full_like(
            spectral_centroid,
            torch.nan,
        )

        high_fraction = torch.full_like(
            spectral_centroid,
            torch.nan,
        )

        high_low_ratio = torch.full_like(
            spectral_centroid,
            torch.nan,
        )

        if good.any():
            centroid_numerator = (
                power
                * radial_k[None, :]
            ).sum(
                dim=1
            )

            spectral_centroid[good] = (
                centroid_numerator[good]
                / total_power[good]
            )

            p_low = power[
                :,
                low_mask,
            ].sum(
                dim=1
            )

            p_high = power[
                :,
                high_mask,
            ].sum(
                dim=1
            )

            low_fraction[good] = (
                p_low[good]
                / total_power[good]
            )

            high_fraction[good] = (
                p_high[good]
                / total_power[good]
            )

            ratio_good = (
                good
                & (p_low > 0)
            )

            high_low_ratio[
                ratio_good
            ] = (
                p_high[ratio_good]
                / p_low[ratio_good]
            )

        batch_times = times[
            start:stop
        ]

        scalar_frames.append(
            pd.DataFrame({
                "time": batch_times,
                "low_frequency_power_fraction":
                    low_fraction.numpy(),
                "high_frequency_power_fraction":
                    high_fraction.numpy(),
                "high_low_power_ratio":
                    high_low_ratio.numpy(),
                "spectral_centroid":
                    spectral_centroid.numpy(),
            })
        )

        # --------------------------------------------------------
        # Radially binned power
        # --------------------------------------------------------

        if collect_radial_spectrum:
            binned_power = torch.zeros(
                (
                    batch_count,
                    n_bins,
                ),
                dtype=torch.float32,
            )

            expanded_bin_index = (
                bin_index[None, :]
                .expand(
                    batch_count,
                    -1,
                )
            )

            binned_power.scatter_add_(
                1,
                expanded_bin_index,
                power,
            )

            power_fraction = torch.full(
                (
                    batch_count,
                    n_bins,
                ),
                torch.nan,
                dtype=torch.float32,
            )

            power_fraction[good] = (
                binned_power[good]
                / total_power[
                    good,
                    None,
                ]
            )

            power_fraction_np = (
                power_fraction.numpy()
            )

            spectral_frames.append(
                pd.DataFrame({
                    "leadtime": leadtime,
                    "time": np.repeat(
                        batch_times,
                        n_bins,
                    ),
                    "wavenumber": np.tile(
                        wavenumber_centers,
                        batch_count,
                    ),
                    "power_fraction":
                        power_fraction_np.reshape(-1),
                })
            )

    scalar_df = (
        pd.concat(
            scalar_frames,
            ignore_index=True,
        )
        if scalar_frames
        else pd.DataFrame()
    )

    spectral_df = (
        pd.concat(
            spectral_frames,
            ignore_index=True,
        )
        if spectral_frames
        else pd.DataFrame()
    )

    return (
        scalar_df,
        spectral_df,
    )

def fourier_scale_components(
    field: torch.Tensor,
    mask: torch.Tensor,
    *,
    threshold: float,
    remove_spatial_mean: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct low- and high-wavenumber components of one input field."""

    if field.ndim != 2:
        raise ValueError(f"Expected field with shape (H,W), got {tuple(field.shape)}")
    if mask.shape != field.shape:
        raise ValueError(f"Field/mask mismatch: {tuple(field.shape)} != {tuple(mask.shape)}")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must lie strictly between 0 and 1, got {threshold}.")

    field = field.double()
    mask = mask.to(device=field.device, dtype=torch.bool) & torch.isfinite(field)
    valid_values = field[mask]
    if valid_values.numel() == 0:
        nan_field = torch.full_like(field, torch.nan)
        return nan_field, nan_field.clone()

    offset = valid_values.mean() if remove_spatial_mean else torch.zeros((), dtype=field.dtype, device=field.device)
    prepared = torch.where(mask, field - offset, torch.zeros_like(field))
    height, width = prepared.shape

    fft = torch.fft.fft2(prepared)
    if height * width < 2:
        nan_field = torch.full_like(field, torch.nan)
        return nan_field, nan_field.clone()
    _, radial_k, _ = make_spectral_geometry(
        height, width, dtype=field.dtype, device=field.device,
    )
    low_filter = radial_k < threshold
    high_filter = radial_k >= threshold
    lowpass = torch.fft.ifft2(fft * low_filter.to(dtype=fft.dtype)).real
    highpass = torch.fft.ifft2(fft * high_filter.to(dtype=fft.dtype)).real
    lowpass = torch.where(mask, lowpass, torch.nan)
    highpass = torch.where(mask, highpass, torch.nan)

    return lowpass, highpass

def high_frequency_rms(
    highpass: torch.Tensor,
    mask: torch.Tensor,
    *,
    sigma: float,
) -> torch.Tensor:
    """Return a smoothed local RMS amplitude of the high-pass component."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")
    values = highpass.detach().cpu().numpy().astype(float, copy=True)
    valid = mask.detach().cpu().numpy().astype(bool, copy=False)
    squared = np.where(valid, values ** 2, 0.0)
    weights = gaussian_filter(valid.astype(float), sigma=sigma, mode="nearest")
    smoothed_squared = gaussian_filter(squared, sigma=sigma, mode="nearest")
    rms = np.full_like(values, np.nan, dtype=float)
    good = valid & (weights > 0)
    rms[good] = np.sqrt(smoothed_squared[good] / weights[good])
    return torch.from_numpy(rms)

def summarize_spectra(
    spectra: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    power_column: str = "power_fraction",
) -> pd.DataFrame:
    """Summarize radial power across samples for explicit grouping columns."""
    keys = list(dict.fromkeys([*group_columns, "wavenumber"]))
    return spectra.groupby(keys, as_index=False, sort=True)[power_column].agg(
        median="median",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
        mean="mean",
        count="count",
    )


def aggregate_spectra_by_time(
    spectra: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    power_column: str = "power_fraction",
) -> pd.DataFrame:
    """Average member spectra, not fields, within explicitly defined groups."""
    if spectra.empty:
        return spectra.copy()
    keys = list(dict.fromkeys([*group_columns, "time", "wavenumber"]))
    return spectra.groupby(keys, as_index=False, sort=True)[power_column].mean()


def spearman_vs_wavenumber(
    spectral_df: pd.DataFrame,
    *,
    sample_keys: Sequence[str] = ("time", "sample_within_init"),
    power_column: str = "power_fraction",
    report_p_values: bool = True,
) -> pd.DataFrame:
    """Compute bin-wise rank correlations; suppress p values for pooled members."""
    required = {*sample_keys, "wavenumber", power_column, "metric_improvement"}

    if spectral_df.empty or not required.issubset(spectral_df.columns):
        return pd.DataFrame()

    df = spectral_df[list(required)].copy()

    if df.empty:
        return pd.DataFrame()

    # Keep every member separate. Combine only repeated rows of the same
    # initialization/member/wavenumber bin
    df = (
        df.groupby(
            [*sample_keys, "wavenumber"],
            as_index=False,
        )
        .agg(
            **{power_column: (power_column, "mean")},
            metric_improvement=("metric_improvement", "first"),
        )
)

    rows = []
    for wavenumber, group in df.groupby("wavenumber", sort=True):
        valid = (
            group[[power_column, "metric_improvement"]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        rho = np.nan
        p_value = np.nan

        if (
            len(valid) >= 3
            and valid[power_column].nunique() > 1
            and valid["metric_improvement"].nunique() > 1
        ):
            correlation = spearmanr(
                valid[power_column].to_numpy(dtype=float),
                valid["metric_improvement"].to_numpy(dtype=float),
                nan_policy="omit",
            )
            rho = float(correlation.statistic)
            p_value = float(correlation.pvalue) if report_p_values else np.nan

        rows.append({
            "wavenumber": float(wavenumber),
            "rho": rho,
            "p_value": p_value,
            "n": len(valid),
        })

    correlation_df = pd.DataFrame(rows, columns=["wavenumber", "rho", "p_value", "n"]).sort_values("wavenumber")
    return correlation_df
