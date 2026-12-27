"""Preview or explicitly acquire version-pinned datasets."""

import argparse
import json
import shlex
import shutil
import subprocess

from pathlib import Path

REGISTRY = Path(__file__).with_name("registry.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    rows = json.loads(REGISTRY.read_text())["datasets"]
    datasets = {row["dataset_id"]: row for row in rows}

    if args.list:
        for row in rows:
            print(
                row["dataset_id"],
                row["version"] or "unresolved",
                row["license"] or "unresolved",
                sep=" | "
            )
        return

    if args.dataset not in datasets:
        parser.error("Select a registered dataset")

    row = datasets[args.dataset]

    if not row["version"] or not row["upstream_slug"]:
        parser.error("Exact acquisition source unresolved")

    slug = row["upstream_slug"]
    version = row["version"]

    url = f"https://physionet.org/files/{slug}/{version}/"

    command = [
        "wget", "-r", "-N", "-c", "-np", url
    ]

    print("Source:", row["source_url"])
    print("License:", row["license"])
    print("Scope: entire upstream release")
    print("Command:", shlex.join(command))

    if not args.execute:
        print("Preview only; no files downloaded")
        return

    if args.destination is None:
        parser.error("--destination is required with --execute")

    if shutil.which("wget") is None:
        parser.error("wget is not installed")

    destination = args.destination.expanduser().resolve()

    if destination.exists():
        parser.error("Destination must not already exist")

    destination.mkdir(parents=True)

    subprocess.run(
        command, cwd=destination, check=True
    )


if __name__ == "__main__":
    main()
