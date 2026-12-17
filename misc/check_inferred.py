from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

SINGLE_PATH = Path(
    "/work/cmcc/jd19424/ML/MLBC/experiments/weather_atmo/t2m_t2m_ConUS_tr201910-202312_va202401-202412_te202501-202509_analysis_c-variable_l+0_full-channel_smaat_unet_geomaskedmse/inference/2025-01-01T00:00:00_2025-01-01T00:00:00/test_corrected.zarr"
)

LONG_PATH = Path(
    # "/work/cmcc/jd19424/ML/MLBC/experiments/weather_atmo/t2m_t2m_ConUS_tr201910-202312_va202401-202412_te202501-202509_analysis_c-variable_l+0_full-channel_smaat_unet_geomaskedmse/output/test_corrected.zarr"
    "/work/cmcc/jd19424/ML/MLBC/experiments/weather_atmo/t2m_t2m_ConUS_tr201910-202312_va202401-202412_te202501-202509_analysis_c-variable_l+0_full-channel_smaat_unet_geomaskedmse/inference/2025-01-01T00:00:00_2025-09-30T12:00:00/test_corrected.zarr"
)

VAR = "t2m"

TIME = "2025-01-01T00:00:00"

# Set to None if leadtime is not present as a dimension.
LEADTIME = 72


# ---------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------

single = xr.open_zarr(SINGLE_PATH)
long = xr.open_zarr(LONG_PATH)

print("Single:")
print(single)

print("\nLong:")
print(long)


# ---------------------------------------------------------------------
# Select exactly the same prediction
# ---------------------------------------------------------------------

single_field = single[VAR]
long_field = long[VAR]

if "time" in single_field.dims:
    single_field = single_field.sel(time=TIME)

if "time" in long_field.dims:
    long_field = long_field.sel(time=TIME)

if LEADTIME is not None:
    if "leadtime" in single_field.dims:
        single_field = single_field.sel(leadtime=LEADTIME)

    if "leadtime" in long_field.dims:
        long_field = long_field.sel(leadtime=LEADTIME)


# Make coordinate differences impossible to hide.
single_field, long_field = xr.align(
    single_field,
    long_field,
    join="exact",
)


# ---------------------------------------------------------------------
# Difference
# ---------------------------------------------------------------------

diff = long_field - single_field

single_values = single_field.values
long_values = long_field.values
diff_values = diff.values

finite = np.isfinite(diff_values)

print("\nComparison")
print("-" * 60)

print(
    "exactly equal:",
    np.array_equal(
        single_values,
        long_values,
        equal_nan=True,
    ),
)

print(
    "allclose:",
    np.allclose(
        single_values,
        long_values,
        equal_nan=True,
    ),
)

if finite.any():
    d = diff_values[finite]

    print(f"max abs diff : {np.max(np.abs(d)):.10e}")
    print(f"mean abs diff: {np.mean(np.abs(d)):.10e}")
    print(f"RMSE         : {np.sqrt(np.mean(d**2)):.10e}")
    print(f"mean diff    : {np.mean(d):.10e}")
    print(f"min diff     : {np.min(d):.10e}")
    print(f"max diff     : {np.max(d):.10e}")

    scale = np.abs(single_values[np.isfinite(single_values)])

    if scale.size:
        print(f"single max abs: {np.max(scale):.10e}")


# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5),
    constrained_layout=True,
)

single_field.plot(
    ax=axes[0],
)
axes[0].set_title("Single-period prediction")

long_field.plot(
    ax=axes[1],
)
axes[1].set_title("Long-period prediction")

diff.plot(
    ax=axes[2],
    robust=True,
)
axes[2].set_title("Long - single")

plt.savefig("./inferred_diff.png")
