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
    manifest_dir, seeds=None
):
    root = Path(root).resolve()
    manifest_dir = (root / manifest_dir).resolve()

    if not outputs:
        raise ValueError("Declare at least one output path")

    for supplied in inputs:
        path = root / supplied

        if not path.exists():
            raise FileNotFoundError(path)

        if overlap(path.resolve(), manifest_dir):
            raise ValueError(
                "Input and manifest paths overlap"
            )

    for supplied in outputs:
        output = (root / supplied).resolve()

        if overlap(output, manifest_dir):
            raise ValueError(
                "Manifest and output paths overlap"
            )

        for item in inputs:
            if overlap(output, (root / item).resolve()):
                raise ValueError(
                    "Input and output paths overlap"
                )

    manifest_dir.mkdir(
        parents=True, exist_ok=True
    )

    run_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S"
        )
        + "_" + uuid.uuid4().hex[:12]
    )

    manifest_path = manifest_dir / f"{run_id}.json"

    source_before = source_inventory(root)
    input_before = inventory(inputs, root)
    output_before = inventory(outputs, root)

    record = {
        "schema_version": 1,
        "run_id": run_id,
        "provenance_type": "prospective",
        "status": "running",
        "started_at_utc": utc(),
        "command": list(command),
        "declared_inputs": list(map(str, inputs)),
        "declared_outputs": list(map(str, outputs)),
        "declared_seeds": seeds or [],
        "git_before": {
            "commit": git(root, "rev-parse", "HEAD"),
            "status": git(
                root, "status", "--porcelain=v1"
            )
        },
        "environment": environment(),
        "source_before": source_before,
        "source_fingerprint": fingerprint(source_before),
        "inputs_before": input_before,
        "input_fingerprint": fingerprint(input_before),
        "outputs_before": output_before
    }

    write_manifest(manifest_path, record)

    print(
        f"PROVENANCE | {manifest_path}",
        flush=True
    )

    start = time.monotonic()
    returncode = None
    execution_error = None

    try:
        completed = subprocess.run(
            command, cwd=root, check=False
        )

        returncode = completed.returncode

    except BaseException as exc:
        execution_error = repr(exc)

    finally:
        record.update({
            "finished_at_utc": utc(),
            "elapsed_seconds": time.monotonic() - start,
            "exit_code": returncode,
            "execution_error": execution_error
        })

        try:
            source_after = source_inventory(root)
            input_after = inventory(inputs, root)
            output_after = inventory(outputs, root)

            source_changes = changed(
                source_before, source_after
            )

            input_changes = changed(
                input_before, input_after
            )

            output_changes = changed(
                output_before, output_after
            )

            written_outputs = [
                key for key in output_after
                if output_before.get(key) != output_after[key]
            ]

            record.update({
                "source_after": source_after,
                "inputs_after": input_after,
                "outputs_after": output_after,
                "source_changes": source_changes,
                "input_changes": input_changes,
                "output_changes": output_changes,
                "written_outputs": written_outputs,
                "output_fingerprint": fingerprint(
                    output_after
                ),
                "git_after": {
                    "commit": git(
                        root, "rev-parse", "HEAD"
                    ),
                    "status": git(
                        root, "status", "--porcelain=v1"
                    )
                }
            })

            if execution_error or returncode != 0:
                record["status"] = "failed"

            elif (
                source_changes
                or input_changes
                or record["git_before"]["commit"]
                != record["git_after"]["commit"]
            ):
                record["status"] = "integrity_warning"

            elif not written_outputs:
                record["status"] = "output_warning"

            else:
                record["status"] = "completed"

        except BaseException as exc:
            record["status"] = "verification_failed"
            record["verification_error"] = repr(exc)

        write_manifest(manifest_path, record)

    print(
        f"PROVENANCE | {record['status']}",
        flush=True
    )

    print(
        f"MANIFEST | {manifest_path}",
        flush=True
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
