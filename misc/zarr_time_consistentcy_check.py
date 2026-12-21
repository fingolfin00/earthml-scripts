from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

root = Path(
    "/Users/jacopodallaglio/ML/training/seasonal/data/input"
)

paths = {
    "mslp": root / "sps4_atmo_mslp.zarr",
    "u10": root / "sps4_atmo_u10.zarr",
    "v10": root / "sps4_atmo_v10.zarr",
}

indexes = {}

for variable, path in paths.items():
    ds = xr.open_zarr(
        path,
        consolidated=False,
    )

    index = ds.indexes["time"]
    indexes[variable] = index

    print()
    print(variable)
    print("  index type:", type(index))
    print("  dtype:", index.dtype)
    print("  size:", len(index))
    print("  unique:", index.is_unique)
    print("  monotonic:", index.is_monotonic_increasing)
    print("  first:", index[0])
    print("  last:", index[-1])
    print("  first five:", index[:5].tolist())
    print("  last five:", index[-5:].tolist())

reference_name = "mslp"
reference = indexes[reference_name]

for variable, index in indexes.items():
    if variable == reference_name:
        continue

    print()
    print(f"{reference_name} versus {variable}")
    print("  indexes equal:", reference.equals(index))
    print("  same length:", len(reference) == len(index))

    only_reference = reference.difference(index)
    only_variable = index.difference(reference)

    print(
        f"  only in {reference_name}:",
        only_reference[:20].tolist(),
    )
    print(
        f"  only in {variable}:",
        only_variable[:20].tolist(),
    )

    if len(reference) == len(index):
        reference_values = np.asarray(reference)
        variable_values = np.asarray(index)

        different = np.flatnonzero(
            reference_values != variable_values
        )

        print(
            "  positional mismatches:",
            len(different),
        )

        for position in different[:20]:
            print(
                f"    [{position}] "
                f"{reference_name}={reference[position]!r}, "
                f"{variable}={index[position]!r}"
            )
