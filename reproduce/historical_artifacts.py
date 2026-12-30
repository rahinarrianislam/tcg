"""Verify historical research artifacts against recorded SHA-256 checksums."""

import hashlib
import json
from pathlib import Path


def verify_artifacts(manifest, directory, protocol=None):
    root = Path.cwd().resolve()
    directory = Path(directory).resolve()
    record = json.loads(Path(manifest).read_text())

    if record["status"] != "completed":
        raise RuntimeError("Historical experiment incomplete")

    if record.get("exit_code") != 0:
        raise RuntimeError("Historical experiment failed")

    outputs = record["outputs_after"]

    if not outputs:
        raise RuntimeError("Missing historical output inventory")

    def verify(path, expected):
        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != expected["bytes"]:
            raise RuntimeError(f"Size mismatch: {path}")

        digest = hashlib.sha256()

        with path.open("rb") as handle:
            for block in iter(
                lambda: handle.read(1024 * 1024), b""
            ):
                digest.update(block)

        if digest.hexdigest() != expected["sha256"]:
            raise RuntimeError(f"Artifact mismatch: {path}")

    for filename, expected in outputs.items():
        original = (root / filename).resolve()

        if not original.is_relative_to(directory):
            raise RuntimeError(
                f"Unexpected artifact location: {original}"
            )

        verify(original, expected)

    if protocol is not None:
        verify(
            root / protocol,
            record["inputs_before"][protocol],
        )

    print(
        f"PASS | {directory.name}: "
        f"{len(outputs)} historical artifacts verified"
    )
