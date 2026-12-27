"""Verify local dataset directory availability."""

import json
import os

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

EXTERNAL = Path(
    os.environ.get(
        "TCG_DATA_ROOT",
        str(Path.home() / "tcg-data")
    )
).expanduser()


def main():
    registry = json.loads(
        (HERE / "registry.json").read_text()
    )

    missing = []

    for row in registry["datasets"]:
        scope, relative = row["local_location"].split(":", 1)
        base = ROOT if scope == "repository" else EXTERNAL
        path = base / relative

        exists = path.is_dir()

        print(
            "PASS" if exists else "MISSING",
            row["dataset_id"],
            path,
            sep=" | "
        )

        if not exists:
            missing.append(row["dataset_id"])

    print("Dataset directories:", len(registry["datasets"]))
    print("Missing:", len(missing))
    print("Upstream content integrity: not assessed")

    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
