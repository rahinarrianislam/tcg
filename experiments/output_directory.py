"""Manage experiment output directories and configuration identities."""

from pathlib import Path
import fcntl
import os


def output_directory(name, identity):
    """Use descriptive paths without mixing incompatible runs."""
    identity = str(identity)

    root = Path("results/reproduction")
    root.mkdir(parents=True, exist_ok=True)

    output = root / name

    if output.is_symlink():
        raise RuntimeError(f"Unexpected symbolic link: {output}")

    with (root / ".directory.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)

        output.mkdir(exist_ok=True)
        marker = output / ".experiment_identity"

        if marker.exists():
            if marker.read_text().strip() != identity:
                raise RuntimeError(
                    f"Incompatible experiment configuration: {output}. "
                    "Preserve the existing run before starting another."
                )
        else:
            if any(output.iterdir()):
                raise RuntimeError(
                    f"Unverified existing output directory: {output}"
                )

            temporary = output / ".identity.tmp"
            temporary.write_text(identity + "\n")
            os.replace(temporary, marker)

    return output
