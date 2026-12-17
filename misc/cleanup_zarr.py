from pathlib import Path

import pandas as pd
import xarray as xr


VARIABLE = "tcc"

DATA_TYPE = "forecast"
# DATA_TYPE = "analysis"


# ------------------------------------------------------------------
# Removal policy
# ------------------------------------------------------------------

# Recommended conservative policy:
#
#   flag_nonfinite
#       NaN / Inf fields -> definitely invalid
#
#   flag_constant
#       essentially constant field -> almost certainly invalid
#
#   flag_physical_range
#       impossible values -> invalid, PROVIDED the physical limits in
#       the validity checker are correct for this variable

# DROP_FLAGS = (
#     "flag_nonfinite",
#     "flag_constant",
#     "flag_physical_range",
# )

# Alternative, extremely conservative:
#
DROP_FLAGS = (
    "flag_nonfinite",
)
#
# Alternative, aggressive:
#
# DROP_FLAGS = (
#     "flag_nonfinite",
#     "flag_constant",
#     "flag_physical_range",
#     "flag_statistical_outlier",
#     "flag_temporal_jump",
# )


DATA_STORE = Path(
    f"/work/cmcc/jd19424/ML/MLBC/data/weather_atmo/input/"
    f"{DATA_TYPE}_{VARIABLE}.zarr"
)

OLD_STORE = DATA_STORE.with_name(
    f"{DATA_STORE.stem}_old.zarr"
)

TEMP_STORE = DATA_STORE.with_name(
    f"{DATA_STORE.stem}_clean_tmp.zarr"
)

REPORT_CSV = Path(
    f"zarr_validity/{VARIABLE}_{DATA_TYPE}_validity.csv"
)


def main():

    # ------------------------------------------------------------------
    # Basic safety checks
    # ------------------------------------------------------------------

    if not DATA_STORE.exists():
        raise FileNotFoundError(
            f"Input Zarr does not exist: {DATA_STORE}"
        )

    if not REPORT_CSV.exists():
        raise FileNotFoundError(
            f"Validity report does not exist: {REPORT_CSV}"
        )

    if OLD_STORE.exists():
        raise FileExistsError(
            f"Backup already exists: {OLD_STORE}\n"
            "Remove or rename it manually before running this script."
        )

    if TEMP_STORE.exists():
        raise FileExistsError(
            f"Temporary output already exists: {TEMP_STORE}\n"
            "Remove it before running this script."
        )

    if not DROP_FLAGS:
        raise ValueError(
            "DROP_FLAGS is empty. Nothing can be selected for removal."
        )

    # ------------------------------------------------------------------
    # Load validity report
    # ------------------------------------------------------------------

    report = pd.read_csv(
        REPORT_CSV,
        parse_dates=["time"],
    )

    # Make sure all requested flags exist.
    missing_flags = [
        flag
        for flag in DROP_FLAGS
        if flag not in report.columns
    ]

    if missing_flags:
        raise KeyError(
            "The following DROP_FLAGS are missing from the report: "
            f"{missing_flags}"
        )

    # ------------------------------------------------------------------
    # Select samples to remove
    # ------------------------------------------------------------------

    # Remove a row if ANY selected corruption criterion is True.
    drop_mask = report[list(DROP_FLAGS)].any(
        axis=1
    )

    flagged = report.loc[
        drop_mask
    ].copy()

    print()
    print("=" * 80)
    print("REMOVAL POLICY")
    print("=" * 80)

    print()
    print("Flags used for removal:")

    for flag in DROP_FLAGS:
        print(f"  - {flag}")

    print()
    print(f"Rows selected for removal: {len(flagged)}")

    # ------------------------------------------------------------------
    # Show why samples were selected
    # ------------------------------------------------------------------

    print()
    print("Flags triggered:")

    for flag in DROP_FLAGS:
        count = int(report.loc[drop_mask, flag].sum())
        print(f"  {flag:<30} {count}")

    # Also report the diagnostic flags that we are NOT using.
    diagnostic_flags = [
        "flag_statistical_outlier",
        "flag_temporal_jump",
    ]

    existing_diagnostic_flags = [
        flag
        for flag in diagnostic_flags
        if flag in report.columns
        and flag not in DROP_FLAGS
    ]

    if existing_diagnostic_flags:

        print()
        print("Diagnostic flags NOT used for removal:")

        for flag in existing_diagnostic_flags:
            count = int(report[flag].sum())
            print(f"  {flag:<30} {count}")

    # ------------------------------------------------------------------
    # Any bad leadtime -> remove whole initialization
    # ------------------------------------------------------------------

    # Forecast:
    #
    # If any selected flag is present for one leadtime, the entire
    # initialization time is removed.
    #
    # Analysis:
    #
    # There is one field per time, so this simply removes that time.

    bad_times = (
        flagged["time"]
        .drop_duplicates()
        .sort_values()
    )

    print()
    print(f"Unique times selected for removal: {len(bad_times)}")

    if DATA_TYPE == "forecast" and "leadtime" in flagged.columns:

        print()
        print("Selected fields by leadtime:")

        counts = (
            flagged
            .groupby("leadtime")
            .size()
        )

        for leadtime, count in counts.items():
            print(f"  {leadtime:>3} h: {count}")

    if len(bad_times) == 0:
        print()
        print("No samples match the selected removal criteria.")
        print("Nothing to clean.")
        return

    # ------------------------------------------------------------------
    # Show selected times before doing anything destructive
    # ------------------------------------------------------------------

    print()
    print("=" * 80)
    print("TIMES TO REMOVE")
    print("=" * 80)
    print()

    print(bad_times.to_string(index=False))

    # ------------------------------------------------------------------
    # Open data
    # ------------------------------------------------------------------

    ds = xr.open_zarr(
        DATA_STORE,
        consolidated=False,
        chunks="auto",
    )

    print()
    print("=" * 80)
    print("ORIGINAL DATASET")
    print("=" * 80)
    print()
    print(ds)

    # ------------------------------------------------------------------
    # Build keep mask
    # ------------------------------------------------------------------

    bad_times_index = pd.DatetimeIndex(
        bad_times
    )

    data_times = ds["time"].to_index()

    missing_bad_times = bad_times_index.difference(
        data_times
    )

    if len(missing_bad_times):

        print()
        print(
            f"WARNING: {len(missing_bad_times)} selected times "
            "from the report are not present in the Zarr."
        )

        print(missing_bad_times)

    keep = ~data_times.isin(
        bad_times_index
    )

    n_original = ds.sizes["time"]
    n_removed = int((~keep).sum())
    n_remaining = int(keep.sum())

    print()
    print("=" * 80)
    print("REMOVAL SUMMARY")
    print("=" * 80)
    print()

    print(f"Original times: {n_original}")
    print(f"Removing:       {n_removed}")
    print(f"Remaining:      {n_remaining}")
    print(f"Removed:        {100 * n_removed / n_original:.3f}%")

    if n_removed == 0:
        ds.close()

        raise RuntimeError(
            "The report contains selected samples, but none of their "
            "times matched the Zarr dataset."
        )

    # ------------------------------------------------------------------
    # Filter
    # ------------------------------------------------------------------

    ds_clean = ds.isel(
        time=keep
    )

    print()
    print("Clean dataset:")
    print(ds_clean)

    # ------------------------------------------------------------------
    # Write temporary cleaned Zarr
    # ------------------------------------------------------------------

    print()
    print("=" * 80)
    print("WRITING CLEANED DATASET")
    print("=" * 80)
    print()
    print(f"Temporary output: {TEMP_STORE}")

    ds_clean.to_zarr(
        TEMP_STORE,
        mode="w",
        consolidated=True,
        zarr_format=2,
    )

    # Close references to the original store before renaming directories.
    ds_clean.close()
    ds.close()

    # ------------------------------------------------------------------
    # Validate temporary store
    # ------------------------------------------------------------------

    print()
    print("=" * 80)
    print("VALIDATING CLEANED DATASET")
    print("=" * 80)

    check = xr.open_zarr(
        TEMP_STORE,
        consolidated=True,
        chunks=None,
    )

    print()
    print(check)

    if check.sizes["time"] != n_remaining:

        check.close()

        raise RuntimeError(
            "Validation failed: cleaned dataset has the wrong number "
            "of time samples.\n"
            f"Expected: {n_remaining}\n"
            f"Found:    {check.sizes['time']}"
        )

    remaining_bad = (
        check["time"]
        .to_index()
        .isin(bad_times_index)
    )

    if remaining_bad.any():

        check.close()

        raise RuntimeError(
            "Validation failed: selected bad times are still present "
            "in the cleaned Zarr."
        )

    check.close()

    print()
    print("Validation successful.")
    print(f"Clean time samples: {n_remaining}")
    print("No selected bad times remain.")

    # ------------------------------------------------------------------
    # Replace original safely
    # ------------------------------------------------------------------

    print()
    print("=" * 80)
    print("REPLACING ORIGINAL DATASET")
    print("=" * 80)

    print()
    print("Original:")
    print(f"  {DATA_STORE}")

    print()
    print("Backup:")
    print(f"  {OLD_STORE}")

    print()
    print("Moving original -> backup...")

    DATA_STORE.rename(
        OLD_STORE
    )

    try:

        print("Moving cleaned dataset -> original name...")

        TEMP_STORE.rename(
            DATA_STORE
        )

    except Exception:

        print()
        print("ERROR while installing cleaned dataset.")
        print("Restoring original dataset...")

        if not DATA_STORE.exists() and OLD_STORE.exists():

            OLD_STORE.rename(
                DATA_STORE
            )

        raise

    # ------------------------------------------------------------------
    # Final validation
    # ------------------------------------------------------------------

    print()
    print("=" * 80)
    print("FINAL VALIDATION")
    print("=" * 80)

    final = xr.open_zarr(
        DATA_STORE,
        consolidated=True,
        chunks=None,
    )

    if final.sizes["time"] != n_remaining:

        final.close()

        raise RuntimeError(
            "Final validation failed: unexpected number of time samples."
        )

    if (
        final["time"]
        .to_index()
        .isin(bad_times_index)
        .any()
    ):

        final.close()

        raise RuntimeError(
            "Final validation failed: selected bad samples remain."
        )

    print()
    print(final)

    final.close()

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print()
    print(f"Variable:         {VARIABLE}")
    print(f"Data type:        {DATA_TYPE}")
    print(f"Original samples: {n_original}")
    print(f"Removed samples:  {n_removed}")
    print(f"Final samples:    {n_remaining}")
    print(f"Removed fraction: {100 * n_removed / n_original:.3f}%")

    print()
    print("Removal criteria:")

    for flag in DROP_FLAGS:
        print(f"  - {flag}")

    print()
    print("Cleaned store:")
    print(f"  {DATA_STORE}")

    print()
    print("Original backup:")
    print(f"  {OLD_STORE}")


if __name__ == "__main__":
    main()
