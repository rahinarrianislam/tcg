"""Replay frozen physiological inference across CPU architectures."""

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "model"))

from tcg import TCGModel
from modeling_tcg import read_record, measurements

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    started = time.monotonic()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)

    label = sys.argv[1]
    output = Path(sys.argv[2])

    assert not output.exists()

    manifest = json.loads(
        (root / "manifest.json").read_text()
    )

    for name, expected in manifest["model_sha256"].items():
        assert digest(root / "model" / name) == expected

    model = TCGModel.from_pretrained(root / "model")
    ensemble = model._ensemble

    assert len(model.codes) == 92
    assert len(ensemble.members) == 3

    print("Platform:", platform.platform(), flush=True)
    print("PyTorch:", torch.__version__, flush=True)
    print("NumPy:", np.__version__, flush=True)

    keys = (
        "native_logits",
        "corrections",
        "acute",
        "members",
        "enhanced",
    )

    names = (
        "morphology",
        "timing",
        "qrs",
        "atrial",
        "rhythm",
    )

    outputs = {key: [] for key in keys}
    features = {name: [] for name in names}
    shapes = {name: [] for name in names}

    entries = manifest["records"]
    maximum_stage_error = 0.0

    with torch.inference_mode():
        for start in range(0, len(entries), 24):
            records = []

            for entry in entries[start:start+24]:
                path = root / "records" / entry["file"]

                assert digest(path) == entry["sha256"]

                record = read_record(
                    path,
                    entry["ecg_id"],
                    np.asarray(entry["qrs_samples"]),
                )

                records.append(record)

                values = measurements(
                    record, ensemble.stats
                )

                assert len(values) == len(names)

                for name, value in zip(names, values):
                    a = np.asarray(value)
                    assert not np.isinf(a).any()

                    features[name].append(
                        a.reshape(-1).copy()
                    )

                    shapes[name].append(
                        json.dumps(list(a.shape))
                    )

            result = ensemble(records)

            assert set(result) == set(keys)

            for key in keys:
                value = np.asarray(result[key])
                assert np.isfinite(value).all()
                outputs[key].append(value.copy())

            for parent, acute, old in ensemble.pairs:
                for key in ("members", "enhanced"):
                    p = result[key]

                    error = np.max(np.abs(
                        p[..., acute] + p[..., old]
                        - p[..., parent]
                    ))

                    maximum_stage_error = max(
                        maximum_stage_error, float(error)
                    )

            end = start + len(records)

            if start == 0 or end % 240 == 0:
                print(
                    f"{label} | {end}/{len(entries)}",
                    flush=True,
                )

    arrays = {
        key: np.concatenate(
            values,
            axis=0 if key == "enhanced" else 1,
        )
        for key, values in outputs.items()
    }

    assert arrays["native_logits"].shape == (3, 2173, 71)
    assert arrays["corrections"].shape == (3, 2173, 71)
    assert arrays["acute"].shape == (3, 2173, 21)
    assert arrays["members"].shape == (3, 2173, 92)
    assert arrays["enhanced"].shape == (2173, 92)

    for name in names:
        arrays[f"feature_{name}"] = np.concatenate(
            features[name]
        )

        arrays[f"shape_{name}"] = np.asarray(
            shapes[name]
        )

    arrays["codes"] = np.asarray(model.codes)

    arrays["ecg_id"] = np.asarray([
        e["ecg_id"] for e in entries
    ])

    arrays["patient_id"] = np.asarray([
        e["patient_id"] for e in entries
    ])

    arrays["maximum_stage_error"] = np.asarray(
        maximum_stage_error
    )

    assert maximum_stage_error <= 1e-12

    for name, expected in manifest["model_sha256"].items():
        assert digest(root / "model" / name) == expected

    with output.open("xb") as handle:
        np.savez_compressed(handle, **arrays)

    print("PASS | All 2173 ECGs")
    print("PASS | All 92 outputs")
    print("PASS | Staging conservation")
    print("Maximum staging residual:", maximum_stage_error)
    print("Output SHA256:", digest(output))
    print("Elapsed seconds:", time.monotonic() - started)

if __name__ == "__main__":
    main()
