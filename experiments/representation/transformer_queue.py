"""Run the hierarchical Transformer and matched control sequentially."""

import fcntl
import subprocess
import sys
from pathlib import Path


LOGS = Path.home() / "tcg-runs"

JOBS = (
    (
        "experiments.representation.ac15_hierarchical",
        "ac15_hierarchical.log",
    ),
    (
        "experiments.representation.ac14b_control",
        "ac14b_control.log",
    ),
)


def main():
    # Acquire an exclusive queue lock to prevent duplicate model launches.
    LOGS.mkdir(parents=True, exist_ok=True)

    lock = (LOGS / "transformer_queue.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    failed = []

    # Keep GPU-intensive jobs sequential to reduce memory contention.
    for module, filename in JOBS:
        print(f"STARTING | {module}", flush=True)

        with (LOGS / filename).open("a") as stream:
            stream.write(f"\n=== NEW SESSION | {module} ===\n")
            stream.flush()

            result = subprocess.run(
                [sys.executable, "-B", "-u", "-m", module],
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )

        print(
            f"FINISHED | {module} | exit={result.returncode}",
            flush=True,
        )

        if result.returncode:
            failed.append(module)

    if failed:
        raise RuntimeError(f"Failed experiments: {failed}")

    print("DONE | Transformer queue", flush=True)


if __name__ == "__main__":
    main()
