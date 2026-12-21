from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# Paths
# ============================================================

root = Path(
    "/Users/jacopodallaglio/ML/training/seasonal"
)

processed_root = root / "data/input"
download_root = root / "data/download"

# fc_path = processed_root / "sps4_atmo_t2m.zarr"
# an_path = processed_root / "era5_t2m.zarr"
fc_path = processed_root / "sps4_ocean_ssh.zarr"
an_path = processed_root / "oras5_ssh.zarr"

raw_fc_root = download_root / "sps4_seasonal"
# raw_an_root = download_root / "era5_monthly"
raw_an_root = download_root / "oras5_monthly"

log_file = Path("audit_zarr_seasonal.log")


# ============================================================
# Settings
# ============================================================

variable_fc = "zos"
variable_an = "ssh"

# forecast_prefix = "cmcc_sps4_atmo"
# analysis_prefix = f"era5_{variable}_monthly"
forecast_prefix = f"cmcc_sps4_ocean_{variable_fc}"
analysis_prefix = f"oras5_{variable_an}_monthly"

checks = [
    ("2000-01-01", 1),
    ("2000-01-01", 2),
    ("2000-01-01", 6),
    ("2012-06-01", 1),
    ("2012-06-01", 6),
]

coord_tolerance = 1e-6


# ============================================================
# Logging
# ============================================================

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


log_handle = log_file.open("w")

sys.stdout = Tee(sys.__stdout__, log_handle)
sys.stderr = Tee(sys.__stderr__, log_handle)


# ============================================================
# Helpers
# ============================================================

def _find_name(
    obj: xr.Dataset | xr.DataArray,
    candidates: tuple[str, ...],
) -> str | None:
    names = set(obj.dims) | set(obj.coords)

    for name in candidates:
        if name in names:
            return name

    return None


def _get_variable(
    ds: xr.Dataset,
    preferred: str,
) -> xr.DataArray:
    if preferred in ds:
        return ds[preferred]

    if len(ds.data_vars) == 1:
        return next(iter(ds.data_vars.values()))

    raise ValueError(
        f"Variable {preferred!r} not found. "
        f"Available variables: {list(ds.data_vars)}"
    )


def _spatial_dims(
    da: xr.DataArray,
) -> tuple[str, str]:
    lat = _find_name(
        da,
        ("latitude", "lat", "y"),
    )

    lon = _find_name(
        da,
        ("longitude", "lon", "x"),
    )

    if lat is None or lon is None:
        raise ValueError(
            f"Could not identify spatial dimensions in {da.dims}"
        )

    return lat, lon


def _reduce_non_spatial(
    da: xr.DataArray,
) -> xr.DataArray:
    lat, lon = _spatial_dims(da)

    extra_dims = [
        dim
        for dim in da.dims
        if dim not in {lat, lon}
    ]

    for dim in extra_dims:
        if da.sizes[dim] == 1:
            da = da.isel({dim: 0})

        elif dim.lower() in {
            "realization",
            "member",
            "number",
            "ensemble",
        }:
            da = da.mean(
                dim,
                skipna=True,
            )

        else:
            raise ValueError(
                f"Unexpected dimension {dim!r} "
                f"in {da.dims}"
            )

    return da.squeeze(drop=True)


def _standardize_spatial_coords(
    da: xr.DataArray,
) -> xr.DataArray:
    lat, lon = _spatial_dims(da)

    rename = {}

    if lat != "latitude":
        rename[lat] = "latitude"

    if lon != "longitude":
        rename[lon] = "longitude"

    if rename:
        da = da.rename(rename)

    if float(da.longitude.max()) > 180:
        da = (
            da.assign_coords(
                longitude=(
                    (da.longitude + 180) % 360
                ) - 180
            )
            .sortby("longitude")
        )

    return da.sortby("latitude")


def _align_fields(
    reference: xr.DataArray,
    candidate: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    reference = _standardize_spatial_coords(reference)
    candidate = _standardize_spatial_coords(candidate)

    same_lat = (
        reference.sizes["latitude"]
        == candidate.sizes["latitude"]
        and np.allclose(
            reference.latitude.values,
            candidate.latitude.values,
            atol=coord_tolerance,
        )
    )

    same_lon = (
        reference.sizes["longitude"]
        == candidate.sizes["longitude"]
        and np.allclose(
            reference.longitude.values,
            candidate.longitude.values,
            atol=coord_tolerance,
        )
    )

    if not (same_lat and same_lon):
        candidate = candidate.interp(
            latitude=reference.latitude,
            longitude=reference.longitude,
        )

    return xr.align(
        reference,
        candidate,
        join="exact",
    )


def _difference_stats(
    reference: xr.DataArray,
    candidate: xr.DataArray,
) -> tuple[float, float, float]:
    reference, candidate = _align_fields(
        reference,
        candidate,
    )

    diff = candidate - reference

    mae = float(
        np.abs(diff)
        .mean(skipna=True)
        .values
    )

    rmse = float(
        np.sqrt(
            (diff**2).mean(skipna=True)
        ).values
    )

    max_abs = float(
        np.abs(diff)
        .max(skipna=True)
        .values
    )

    return mae, rmse, max_abs


def _select_month(
    da: xr.DataArray,
    target: pd.Timestamp,
) -> xr.DataArray:
    time_dim = _find_name(
        da,
        (
            "time",
            "valid_time",
            "date",
            "time_counter",
        ),
    )

    if time_dim is None:
        raise ValueError(
            f"Could not identify time coordinate "
            f"in {da.dims}"
        )

    times = pd.DatetimeIndex(
        pd.to_datetime(
            da[time_dim].values
        )
    )

    mask = (
        (times.year == target.year)
        & (times.month == target.month)
    )

    indices = np.flatnonzero(mask)

    if len(indices) != 1:
        raise ValueError(
            f"Expected exactly one entry for "
            f"{target:%Y-%m}, found {len(indices)} "
            f"in coordinate {time_dim!r}"
        )

    return da.isel(
        {time_dim: int(indices[0])}
    )


# ============================================================
# Load processed datasets
# ============================================================

fc = xr.open_zarr(
    fc_path,
    consolidated=False,
)

an = xr.open_zarr(
    an_path,
    consolidated=False,
)

fc_da = _get_variable(
    fc,
    variable_fc,
)

an_da = _get_variable(
    an,
    variable_an,
)


# ============================================================
# Structure
# ============================================================

print("=" * 80)
print("PROCESSED FORECAST")
print("=" * 80)
print(fc_da)

print()

print("=" * 80)
print("PROCESSED ANALYSIS")
print("=" * 80)
print(an_da)


# ============================================================
# Coordinate diagnostics
# ============================================================

print()
print("=" * 80)
print("COORDINATES")
print("=" * 80)

print("\nForecast coordinates:")

for coord in fc_da.coords:
    c = fc_da[coord]

    print(
        f"  {coord:15s} "
        f"dims={c.dims} "
        f"shape={c.shape}"
    )

    if c.ndim == 1:
        print(
            f"    first: {c.values[:5]}"
        )

        print(
            f"    last:  {c.values[-5:]}"
        )


print("\nAnalysis coordinates:")

for coord in an_da.coords:
    c = an_da[coord]

    print(
        f"  {coord:15s} "
        f"dims={c.dims} "
        f"shape={c.shape}"
    )

    if c.ndim == 1:
        print(
            f"    first: {c.values[:5]}"
        )

        print(
            f"    last:  {c.values[-5:]}"
        )


# ============================================================
# Confirm analysis is continuous valid-time data
# ============================================================

print()
print("=" * 80)
print("ANALYSIS TIME AXIS")
print("=" * 80)

an_time_dim = _find_name(
    an_da,
    ("time", "valid_time", "date"),
)

if an_time_dim is None:
    raise ValueError(
        "Processed analysis has no identifiable time coordinate."
    )

an_times = pd.DatetimeIndex(
    pd.to_datetime(
        an_da[an_time_dim].values
    )
)

print(
    "Analysis time dimension:",
    an_time_dim,
)

print(
    "Number of months:",
    len(an_times),
)

print(
    "First:",
    an_times[0],
)

print(
    "Last:",
    an_times[-1],
)

print(
    "Unique:",
    an_times.is_unique,
)

print(
    "Monotonic:",
    an_times.is_monotonic_increasing,
)


# ============================================================
# Verification-time audit
# ============================================================

print()
print("=" * 80)
print("LEADTIME / VALID-TIME AUDIT")
print("=" * 80)

results = []


for init_string, lead in checks:
    init = pd.Timestamp(
        init_string
    )

    print()
    print("-" * 80)

    print(
        f"Initialization: {init:%Y-%m-%d}"
    )

    print(
        f"Leadtime:       {lead}"
    )

    # --------------------------------------------------------
    # Processed forecast field
    # --------------------------------------------------------

    processed_fc = fc_da.sel(
        time=init,
        leadtime=lead,
    )

    processed_fc = _reduce_non_spatial(
        processed_fc
    )

    # --------------------------------------------------------
    # Test both common lead conventions
    # --------------------------------------------------------

    candidates = {
        "init + lead - 1": (
            init
            + pd.DateOffset(
                months=int(lead) - 1
            )
        ),
        "init + lead": (
            init
            + pd.DateOffset(
                months=int(lead)
            )
        ),
    }

    candidate_stats = {}

    for convention, valid_time in candidates.items():

        print()

        print(
            f"Testing {convention}: "
            f"{valid_time:%Y-%m}"
        )

        # ----------------------------------------------------
        # Processed ERA5 at candidate valid time
        # ----------------------------------------------------

        try:
            processed_an = _select_month(
                an_da,
                valid_time,
            )

            processed_an = _reduce_non_spatial(
                processed_an
            )

            print(
                "  Processed ERA5: found"
            )

        except ValueError as exc:
            print(
                f"  Processed ERA5: {exc}"
            )

            continue

        # ----------------------------------------------------
        # Raw ERA5
        # ----------------------------------------------------

        raw_an_path = (
            raw_an_root
            / (
                f"{analysis_prefix}_{valid_time.year}.nc"
            )
        )

        if not raw_an_path.exists():
            print(
                f"  Raw ERA5 file missing: "
                f"{raw_an_path}"
            )

            continue

        with xr.open_dataset(
            raw_an_path
        ) as raw_an:

            raw_an_da = _get_variable(
                raw_an,
                variable_an,
            )

            raw_an_field = _select_month(
                raw_an_da,
                valid_time,
            )

            raw_an_field = _reduce_non_spatial(
                raw_an_field
            )

            # ------------------------------------------------
            # Processed ERA5 versus raw ERA5
            # ------------------------------------------------

            mae, rmse, max_abs = (
                _difference_stats(
                    processed_an,
                    raw_an_field,
                )
            )

            print(
                "  Processed ERA5 vs raw ERA5:"
            )

            print(
                f"    MAE     = {mae:.10g}"
            )

            print(
                f"    RMSE    = {rmse:.10g}"
            )

            print(
                f"    MAX ABS = {max_abs:.10g}"
            )

        # ----------------------------------------------------
        # Forecast versus analysis
        #
        # This is NOT expected to be zero. It is only useful
        # for comparing which candidate valid month behaves
        # like the forecast's actual verification month.
        # ----------------------------------------------------

        mae, rmse, max_abs = (
            _difference_stats(
                processed_fc,
                processed_an,
            )
        )

        candidate_stats[convention] = rmse

        print(
            "  Forecast vs processed ERA5:"
        )

        print(
            f"    MAE     = {mae:.6f}"
        )

        print(
            f"    RMSE    = {rmse:.6f}"
        )

        print(
            f"    MAX ABS = {max_abs:.6f}"
        )


    # --------------------------------------------------------
    # Report candidate comparison
    # --------------------------------------------------------

    if candidate_stats:
        best = min(
            candidate_stats,
            key=candidate_stats.get,
        )

        print()

        print(
            "Smallest FC-ERA5 RMSE candidate:"
        )

        print(
            f"  {best}: "
            f"{candidate_stats[best]:.6f}"
        )

        results.append(best)


# ============================================================
# Raw forecast metadata
# ============================================================

print()
print("=" * 80)
print("RAW SPS4 FILE INSPECTION")
print("=" * 80)

checked_year_months = sorted(
    {
        (
            pd.Timestamp(init).year,
            pd.Timestamp(init).month,
        )
        for init, _ in checks
    }
)

for year, month in checked_year_months:

    raw_fc_path = (
        raw_fc_root
        / f"{forecast_prefix}_{year}_{month:02d}.nc"
    )

    print()
    print(raw_fc_path)

    if not raw_fc_path.exists():
        print("  FILE NOT FOUND")
        continue

    with xr.open_dataset(
        raw_fc_path
    ) as raw_fc:

        print(raw_fc)

        print("\nCoordinates:")

        for coord in raw_fc.coords:
            c = raw_fc[coord]

            print(
                f"  {coord}: "
                f"dims={c.dims}, "
                f"shape={c.shape}"
            )

            if c.size <= 20:
                print(
                    "   ",
                    c.values,
                )

            elif c.ndim == 1:
                print(
                    "    first:",
                    c.values[:5],
                )

                print(
                    "    last:",
                    c.values[-5:],
                )


# ============================================================
# Summary
# ============================================================

print()
print("=" * 80)
print("SUMMARY")
print("=" * 80)

print(
    "Processed ERA5 storage:"
)

print(
    "  continuous monthly valid-time series"
)

print(
    "  no leadtime dimension"
)

print()

if results and len(set(results)) == 1:
    print(
        "All FC/ERA5 comparisons prefer:"
    )

    print(
        f"  {results[0]}"
    )

else:
    print(
        "No unique lead convention inferred yet."
    )

    if results:
        print(
            "Candidates selected:",
            results,
        )

print()
print(
    f"Full output saved to: "
    f"{log_file.resolve()}"
)

log_handle.close()
