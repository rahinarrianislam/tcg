"""Record experiment provenance without modifying research modules."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path


def utc():
    return datetime.now(timezone.utc).isoformat()


def git(root, *args):
    return subprocess.check_output(
        ["git", *args], cwd=root, text=True
    ).strip()


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def inventory(paths, root):
    records = {}

    for supplied in paths:
        path = root / supplied

        if path.is_symlink():
            raise ValueError(f"Symlink not supported: {path}")

        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(path.rglob("*"))
        else:
            continue

        for candidate in candidates:
            if candidate.is_symlink():
                raise ValueError(
                    f"Symlink not supported: {candidate}"
                )

            if not candidate.is_file():
                continue

            resolved = candidate.resolve()

            try:
                key = str(resolved.relative_to(root))
            except ValueError:
                key = str(resolved)

            before = resolved.stat()
            digest = sha256(resolved)
            after = resolved.stat()

            if (
                before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ino != after.st_ino
            ):
                raise RuntimeError(
                    f"File changed while hashing: {resolved}"
                )

            records[key] = {
                "bytes": after.st_size,
                "sha256": digest
            }

    return dict(sorted(records.items()))


def source_inventory(root):
    listing = subprocess.check_output(
        [
            "git", "ls-files", "-z",
            "--cached", "--others",
            "--exclude-standard"
        ],
        cwd=root
    )

    paths = [
        os.fsdecode(item)
        for item in listing.split(b"\0")
        if item
    ]

    suffixes = {
        ".py", ".toml", ".yaml", ".yml",
        ".ini", ".cfg", ".sh", ".lock"
    }

    selected = [
        path for path in paths
        if (
            Path(path).suffix in suffixes
            or Path(path).name.startswith("requirements")
        )
        and (root / path).is_file()
    ]

    return inventory(selected, root)


def fingerprint(value):
    encoded = json.dumps(
        value, sort_keys=True,
        separators=(",", ":")
    ).encode()

    return hashlib.sha256(encoded).hexdigest()


def environment():
    packages = {}

    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")

        if name:
            packages[name] = dist.version

    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": dict(sorted(packages.items()))
    }


def write_manifest(path, record):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(record, indent=2) + "\n"
    )

    temporary.replace(path)


def changed(before, after):
    return sorted(
        key for key in set(before) | set(after)
        if before.get(key) != after.get(key)
    )


def overlap(a, b):
    return (
        a == b
        or a in b.parents
        or b in a.parents
    )


def run(
    root, command, inputs, outputs,
    manifest_dir=None, seeds=None
):
    """Execute an experiment with lightweight integrity checks."""
    root = Path(root).resolve()

    inputs = [(root / p).resolve() for p in inputs]
    outputs = [root / p for p in outputs]

    if not outputs:
        raise ValueError("Declare at least one output")

    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(path)

    for output in outputs:
        if output.is_symlink():
            raise ValueError(
                f"Cannot overwrite historical alias: {output}"
            )

        for source in inputs:
            if overlap(output.resolve(), source):
                raise ValueError(
                    "Input and output paths overlap"
                )

    def snapshot(paths):
        records = {}

        for path in paths:
            if path.is_file():
                candidates = [path]
            elif path.is_dir():
                candidates = path.rglob("*")
            else:
                continue

            for candidate in candidates:
                if candidate.is_file():
                    resolved = candidate.resolve()
                    stat = resolved.stat()

                    records[str(resolved)] = (
                        stat.st_size,
                        stat.st_mtime_ns,
                        stat.st_ino,
                    )

        return records

    commit = git(root, "rev-parse", "HEAD")
    input_before = snapshot(inputs)
    output_before = snapshot(outputs)

    record = {
        "status": "running",
        "command": list(map(str, command)),
        "declared_inputs": list(map(str, inputs)),
        "declared_outputs": list(map(str, outputs)),
        "declared_seeds": list(seeds or []),
        "git_commit": commit,
        "git_status": git(
            root, "status", "--porcelain=v1"
        ),
        "python": sys.version,
    }

    print("EXPERIMENT |", record["command"], flush=True)
    print("GIT |", commit, flush=True)
    print("SEEDS |", record["declared_seeds"], flush=True)

    start = time.monotonic()

    completed = subprocess.run(
        command, cwd=root, check=False
    )

    record["exit_code"] = completed.returncode
    record["elapsed_seconds"] = time.monotonic() - start

    if completed.returncode != 0:
        record["status"] = "failed"

    elif (
        snapshot(inputs) != input_before
        or git(root, "rev-parse", "HEAD") != commit
    ):
        record["status"] = "integrity_warning"

    else:
        output_after = snapshot(outputs)

        written = [
            key for key, value in output_after.items()
            if output_before.get(key) != value
        ]

        record["written_outputs"] = written

        if not written or not all(
            path.exists() for path in outputs
        ):
            record["status"] = "output_warning"
        else:
            record["status"] = "completed"

    print(
        "EXPERIMENT STATUS |",
        record["status"],
        flush=True,
    )

    return record


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--module", required=True)
    parser.add_argument(
        "--input", action="append", default=[]
    )
    parser.add_argument(
        "--output", action="append", required=True
    )
    parser.add_argument(
        "--seed", action="append", type=int, default=[]
    )
    parser.add_argument(
        "--manifest-dir",
        default="results/_provenance"
    )
    parser.add_argument(
        "arguments", nargs=argparse.REMAINDER
    )

    args = parser.parse_args()

    root = Path(
        git(Path.cwd(), "rev-parse", "--show-toplevel")
    ).resolve()

    arguments = args.arguments

    if arguments and arguments[0] == "--":
        arguments = arguments[1:]

    command = [
        sys.executable, "-B", "-u",
        "-m", args.module, *arguments
    ]

    record = run(
        root=root,
        command=command,
        inputs=args.input,
        outputs=args.output,
        manifest_dir=args.manifest_dir,
        seeds=args.seed
    )

    if record["status"] != "completed":
        code = record.get("exit_code")
        sys.exit(code if code and code > 0 else 1)


if __name__ == "__main__":
    main()
