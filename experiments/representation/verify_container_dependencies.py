"""Verify container dependency wheels and generate a cross-platform hash lock."""

import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(text):
    result = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        require(line.count("==") == 1, f"Unpinned dependency: {line}")
        name, version = line.split("==")
        name = canonicalize_name(name)
        require(name not in result, f"Duplicate dependency: {name}")
        result[name] = str(Version(version))
    return result


def audit(root, label):
    import pywt

    root = Path(root)
    destination = root / label
    destination.mkdir(exist_ok=True)
    wheels = destination / "wheels"
    wheels.mkdir(exist_ok=True)

    expected_machine = {
        "arm64": "aarch64",
        "amd64": "x86_64",
    }[label]

    require(
        platform.machine() == expected_machine,
        "Unexpected architecture",
    )

    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        text=True,
    )

    installed = inventory(frozen)
    expected = inventory((root / f"requirements_{label}.txt").read_text())

    require(installed == expected, "Dependency inventory changed")

    requirements = destination / "pypi_requirements.txt"
    requirements.write_text(
        "".join(
            f"{name}=={version}\n"
            for name, version in sorted(installed.items())
            if name != "torch"
        )
    )

    command = [
        sys.executable, "-m", "pip", "--isolated",
        "download", "--no-cache-dir",
        "--only-binary=:all:", "--no-deps",
        "--dest", str(wheels),
    ]

    subprocess.run(
        command + [
            "--index-url", "https://pypi.org/simple",
            "-r", str(requirements),
        ],
        check=True,
    )

    subprocess.run(
        command + [
            "--index-url", "https://download.pytorch.org/whl/cpu",
            f"torch=={installed['torch']}",
        ],
        check=True,
    )

    records = {}

    for wheel in sorted(wheels.glob("*.whl")):
        name, version, _, _ = parse_wheel_filename(wheel.name)
        name = canonicalize_name(name)

        require(name in installed, f"Unexpected wheel: {wheel.name}")
        require(str(version) == installed[name], f"Version mismatch: {name}")
        require(name not in records, f"Multiple wheels: {name}")

        records[name] = {
            "version": str(version),
            "filename": wheel.name,
            "sha256": digest(wheel),
        }

    require(set(records) == set(installed), "Incomplete wheel inventory")

    record = records["pywavelets"]
    wheel = wheels / record["filename"]

    url = f"https://pypi.org/pypi/PyWavelets/{record['version']}/json"

    with urllib.request.urlopen(url, timeout=60) as response:
        release = json.load(response)

    official = next(
        (
            item for item in release["urls"]
            if item["filename"] == wheel.name
        ),
        None,
    )

    require(official is not None, "Wheel absent from official PyPI release")
    require(
        official["digests"]["sha256"] == record["sha256"],
        "Official PyWavelets SHA256 mismatch",
    )

    print("PASS | Official PyWavelets wheel digest", flush=True)

    distribution = metadata.distribution("PyWavelets")
    compared = 0

    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if not name.startswith("pywt/") or name.endswith("/"):
                continue

            if "__pycache__" in name or name.endswith(".pyc"):
                continue

            local = Path(distribution.locate_file(name))

            require(local.is_file(), f"Installed file missing: {name}")
            require(
                local.read_bytes() == archive.read(name),
                f"Installed PyWavelets file differs: {name}",
            )
            compared += 1

    require(compared > 0, "No package files compared")

    print(f"PASS | {compared} PyWavelets files match official wheel")
    print("Distribution version:", distribution.version)
    print("Module version:", pywt.__version__)
    print(f"PASS | {len(records)} pinned dependency wheels")

    report = {
        "architecture": label,
        "packages": records,
        "pywavelets": {
            "distribution_version": distribution.version,
            "module_version": pywt.__version__,
            "official_wheel_verified": True,
            "installed_files_verified": compared,
        },
    }

    (destination / "wheel_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


def merge(root):
    root = Path(root)

    left = json.loads(
        (root / "arm64/wheel_manifest.json").read_text()
    )["packages"]

    right = json.loads(
        (root / "amd64/wheel_manifest.json").read_text()
    )["packages"]

    require(set(left) == set(right), "Dependency names differ")

    lines = [
        "# Verified Linux ARM64 and AMD64 dependency wheels",
        "# Install using pip --require-hashes.",
        "",
    ]

    for name in sorted(left):
        a, b = left[name], right[name]

        require(
            a["version"] == b["version"],
            f"Cross-platform version mismatch: {name}",
        )

        hashes = sorted({a["sha256"], b["sha256"]})

        lines.append(
            f"{name}=={a['version']}"
            + "".join(f" --hash=sha256:{h}" for h in hashes)
        )

    path = root / "docker" / "cpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")

    print(f"PASS | {len(left)} fully pinned dependencies")
    print("PASS | Both architectures represented")
    print("Lock SHA256:", digest(path))


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        audit(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "merge":
        merge(sys.argv[2])
    else:
        raise ValueError("Unknown verification stage")
