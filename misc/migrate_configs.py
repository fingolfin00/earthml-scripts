
import json
import shutil
from datetime import datetime

from earthml import Settings
from earthml.base.settings import CONFIG_COMPARE_IGNORE

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "run"))

from selection import get_selection


# Confirm this matches the original training behavior
INTERPOLATE_ANALYSIS = True

DRY_RUN = False


def main() -> None:
    root, candidates = get_selection()

    print(f"Campaign: {root}")
    print(f"Dry run: {DRY_RUN}")

    migrations = []

    for expected in candidates:
        path = expected.config_path

        print("=" * 80)
        print(path)

        if not path.is_file():
            print("SKIP: config.json not found")
            continue

        with path.open() as f:
            raw = json.load(f)

        if "interpolate_analysis" in raw:
            print("SKIP: already migrated")
            continue

        saved = Settings.from_json(
            path,
            interpolate_analysis=INTERPOLATE_ANALYSIS,
        )

        differences = expected.config_differences(
            saved,
            ignore=CONFIG_COMPARE_IGNORE,
        )

        if differences:
            print("Configuration differences:")

            for name, (current, previous) in differences.items():
                print(f"  {name}:")
                print(f"    current: {current}")
                print(f"    saved:   {previous}")

            raise RuntimeError(
                "Scientific configuration mismatch. "
                "No configurations have been modified."
            )

        if saved.config_path.resolve() != path.resolve():
            raise RuntimeError(
                f"Saved configuration resolves to a different path: "
                f"{saved.config_path}"
            )

        migrations.append((path, saved))

        print("OK: compatible with current campaign")
        print(f"New config hash: {saved.config_hash}")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    for path, saved in migrations:
        if DRY_RUN:
            print(f"Would migrate: {path}")
            continue

        backup = path.with_name(
            f"config.json.bak_{timestamp}"
        )

        shutil.copy2(path, backup)

        saved.save_config()

        print(f"Migrated: {path}")
        print(f"Backup:   {backup}")

    print("=" * 80)
    print(f"Configurations eligible for migration: {len(migrations)}")


if __name__ == "__main__":
    main()
