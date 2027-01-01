"""Verify internal Transformer representations and physiological contributions across CPU platforms."""

import hashlib
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

MANIFEST_SHA = (
    "4fbe90f4fad1851d3c51266510e66ec6ca"
    "753984aeb5dcfc2ffacf6a7af75005"
)

BASELINE_SHA = {
    "macos": (
        "a32ecc7731df106ca525c38fce456ebdbe"
        "4ce0a3b66812eca926038aa32c3ab3"
    ),
    "arm64": (
        "26ffa2b68af2156137d9faf460bdf2edd"
        "c17b1919997907e1f99c509b29e32db"
    ),
    "amd64": (
        "4544112fe738cff086d14b58a391c179"
        "4d854659a239158dd49a1314b2f6554b"
    ),
}

DIRECT = (
    "native_logits",
    "corrections",
    "acute",
    "members",
    "enhanced",
)

TOL = {
    "encoder_tokens": 2e-5,
    "morphology_memory": 2e-5,
    "timing_memory": 2e-5,
    "morphology_attention": 2e-5,
    "timing_attention": 2e-5,
    "fusion_hidden": 2e-5,
    "qrs_attention": 1e-6,
    "qrs_lead_terms": 2e-5,
    "qrs_shift": 2e-5,
    "atrial_terms": 2e-5,
    "atrial_shift": 2e-5,
    "temporal_terms": 2e-5,
    "temporal_shift": 2e-5,
}

PLATFORMS = ("macos", "arm64", "amd64")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_frozen(root):
    path = root / "manifest.json"
    require(digest(path) == MANIFEST_SHA, "Manifest changed")

    manifest = json.loads(path.read_text())
    records = manifest["records"]

    require(len(records) == 2173, "ECG count")
    require(
        len({r["ecg_id"] for r in records}) == 2173,
        "Duplicate ECG identity",
    )
    require(
        len({r["patient_id"] for r in records}) == 1881,
        "Patient count",
    )

    for label, expected in BASELINE_SHA.items():
        require(
            digest(root / f"{label}.npz") == expected,
            f"Frozen baseline changed: {label}",
        )

    for name, expected in manifest["model_sha256"].items():
        path = root / "model" / Path(name).name
        require(digest(path) == expected, f"Model changed: {name}")

    return manifest


def save_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def copy_output(value):
    if isinstance(value, tuple):
        return tuple(copy_output(v) for v in value)
    return value.detach().clone()


@torch.inference_mode()
def inspect_member(member, batch):
    captured = {}
    handles = []

    def attach(name, module, attention=False):
        captured[name] = []

        def hook(_, args, output):
            if attention:
                value = (
                    args[1].detach().clone(),
                    output[0].detach().clone(),
                )
            else:
                value = copy_output(output)

            captured[name].append(value)

        handles.append(module.register_forward_hook(hook))

    attach("encoder", member.encoder.norm)
    attach("fusion", member.fusion.norm)
    attach("attention", member.fusion.attention, True)
    attach("qrs", member.qrs)
    attach("atrial", member.afib)
    attach("temporal", member.stach)

    try:
        raw, delta, acute, probabilities = member(*batch)
    finally:
        for handle in handles:
            handle.remove()

    for name in captured:
        expected = 2 if name == "attention" else 1
        require(
            len(captured[name]) == expected,
            f"Unexpected capture count: {name}",
        )

    x, timing, pad, qrs, afib, stach = batch
    n = len(x)

    encoder = captured["encoder"][0]
    hidden = captured["fusion"][0]

    (morph_memory, hm), (time_memory, ht) = captured["attention"]

    qrs_shift = captured["qrs"][0]
    atrial_shift, atrial_terms = captured["atrial"][0]
    temporal_shift, temporal_terms = captured["temporal"][0]

    require(encoder.shape == (n, 12, 48), "Encoder shape")
    require(hidden.shape == (n, 71, 48), "Fusion shape")
    require(morph_memory.shape == (n, 12, 48), "Morphology shape")
    require(time_memory.shape[:2] == pad.shape, "Timing alignment")
    require(time_memory.shape[-1] == 48, "Timing width")
    require(hm.shape == ht.shape == hidden.shape, "Attention shape")

    require(qrs_shift.shape == (n, 71), "QRS shape")
    require(atrial_terms.shape == (n, 4, 96), "Atrial shape")
    require(temporal_terms.shape == (n, 4, 5), "Temporal shape")

    # Recover signed QRS lead contributions from the frozen head.
    head = member.qrs

    keys = (
        head.key(qrs)
        .reshape(-1, 12, 4, 4)
        .transpose(1, 2)
        + head.lead
    )

    attention = (
        (head.query @ keys.transpose(-1, -2)) / 2
    ).softmax(-1)

    values = (
        qrs[:, None, :, :, None] * head.value
    ).sum(-2)

    qrs_terms = torch.einsum(
        "bhcl,bhld,hcd->bcl",
        attention,
        values,
        head.read,
    )

    require(attention.shape == (n, 4, 71, 12), "QRS attention shape")
    require(qrs_terms.shape == (n, 71, 12), "QRS contribution shape")

    qrs_error = float(
        (qrs_terms.sum(-1) - qrs_shift).abs().max()
    )

    normalization_error = float(
        (attention.sum(-1) - 1).abs().max()
    )

    require(qrs_error <= 2e-5, "QRS contribution conservation")
    require(normalization_error <= 1e-6, "QRS attention normalization")

    require(
        torch.equal(atrial_terms.sum(-1), atrial_shift),
        "Atrial contribution conservation",
    )

    require(
        torch.equal(temporal_terms.sum(-1), temporal_shift),
        "Temporal contribution conservation",
    )

    # Independently reconstruct the actual correction logits.
    reconstructed = qrs_shift.double().clone()

    for (global_i, local_i), shift in zip(
        member.mapping,
        (atrial_shift, temporal_shift),
    ):
        reconstructed[:, global_i] += shift[:, local_i].double()

    require(
        np.array_equal(reconstructed.numpy(), delta),
        "Physiological correction composition",
    )

    # Independently reconstruct the native statement readout.
    logits = (
        hidden * member.fusion.weight
    ).sum(-1) + member.fusion.bias

    require(
        np.array_equal(logits.numpy(), raw),
        "Native logit readout identity",
    )

    arrays = {
        "encoder_tokens": encoder,
        "morphology_memory": morph_memory,
        "timing_memory": time_memory[~pad],
        "morphology_attention": hm,
        "timing_attention": ht,
        "fusion_hidden": hidden,
        "qrs_attention": attention,
        "qrs_lead_terms": qrs_terms,
        "qrs_shift": qrs_shift,
        "atrial_terms": atrial_terms,
        "atrial_shift": atrial_shift,
        "temporal_terms": temporal_terms,
        "temporal_shift": temporal_shift,
    }

    arrays = {
        name: value.cpu().numpy()
        for name, value in arrays.items()
    }

    for name, array in arrays.items():
        require(np.isfinite(array).all(), f"Nonfinite {name}")

    outputs = (raw, delta, acute, probabilities)

    return arrays, outputs, qrs_error, normalization_error


def replay(root, destination, label):
    started = time.monotonic()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)

    expected = {
        "macos": ("Darwin", "arm64"),
        "arm64": ("Linux", "aarch64"),
        "amd64": ("Linux", "x86_64"),
    }

    require(
        (platform.system(), platform.machine()) == expected[label],
        "Unexpected execution platform",
    )

    manifest = verify_frozen(root)
    entries = manifest["records"]

    sys.path.insert(0, str(root / "model"))

    from tcg import TCGModel
    from modeling_tcg import collate, measurements, read_record

    model = TCGModel.from_pretrained(root / "model")
    ensemble = model._ensemble

    require(len(ensemble.members) == 3, "Ensemble members")
    require(len(model.codes) == 92, "Statement inventory")

    ids = np.asarray([r["ecg_id"] for r in entries])
    patients = np.asarray([r["patient_id"] for r in entries])

    with np.load(root / f"{label}.npz", allow_pickle=False) as z:
        reference = {name: z[name] for name in DIRECT}

        np.testing.assert_array_equal(z["ecg_id"], ids)
        np.testing.assert_array_equal(z["patient_id"], patients)
        np.testing.assert_array_equal(z["codes"], model.codes)

    collected = {name: [] for name in TOL}
    offsets = [0]

    maximum_qrs_error = 0.0
    maximum_attention_error = 0.0
    maximum_stage_error = 0.0

    print(f"=== {label.upper()} INTERNAL REPLAY ===", flush=True)
    print("Platform:", platform.platform(), flush=True)
    print("PyTorch:", torch.__version__, flush=True)

    for start in range(0, len(entries), 24):
        group = entries[start:start + 24]
        stop = start + len(group)

        records = []

        for entry in group:
            path = root / "records" / Path(entry["file"]).name

            require(
                digest(path) == entry["sha256"],
                f"Recording changed: {entry['ecg_id']}",
            )

            record = read_record(
                path,
                expected_id=entry["ecg_id"],
                expected_peaks=entry["qrs_samples"],
            )

            records.append(record)
            offsets.append(offsets[-1] + len(record[3]))

        batch = collate([
            measurements(record, ensemble.stats)
            for record in records
        ])

        actual_lengths = (~batch[2]).sum(1).numpy()
        expected_lengths = np.asarray([len(r[3]) for r in records])

        np.testing.assert_array_equal(actual_lengths, expected_lengths)

        internal = []
        outputs = []

        for member in ensemble.members:
            arrays, direct, qrs_error, attention_error = inspect_member(
                member, batch
            )

            internal.append(arrays)
            outputs.append(direct)

            maximum_qrs_error = max(maximum_qrs_error, qrs_error)

            maximum_attention_error = max(
                maximum_attention_error, attention_error
            )

        result = {
            name: np.stack(values)
            for name, values in zip(DIRECT[:4], zip(*outputs))
        }

        result["enhanced"] = result["members"].mean(axis=0)

        # Strict instrumentation noninterference gate.
        for name, actual in result.items():
            expected_values = (
                reference[name][start:stop]
                if name == "enhanced"
                else reference[name][:, start:stop]
            )

            require(
                actual.dtype == expected_values.dtype,
                f"Replay dtype mismatch: {name}",
            )

            np.testing.assert_array_equal(
                actual,
                expected_values,
                err_msg=f"Instrumentation changed {label}: {name}",
            )

        for parent, child_ac, child_old in ensemble.pairs:
            for name in ("members", "enhanced"):
                p = result[name]

                residual = float(np.max(np.abs(
                    p[..., child_ac] +
                    p[..., child_old] -
                    p[..., parent]
                )))

                require(residual <= 1e-12, "Staging conservation")

                maximum_stage_error = max(
                    maximum_stage_error, residual
                )

        for name in TOL:
            collected[name].append(
                np.stack([member[name] for member in internal])
            )

        if stop == len(entries) or start == 0 or stop % 240 == 0:
            print(f"{label} | {stop}/{len(entries)}", flush=True)

    archive = {
        name: np.concatenate(collected.pop(name), axis=1)
        for name in TOL
    }

    archive.update({
        "ecg_id": ids,
        "patient_id": patients,
        "codes": np.asarray(model.codes),
        "beat_offsets": np.asarray(offsets, dtype=np.int64),
        "seeds": np.asarray([44, 45, 46]),
    })

    require(
        archive["timing_memory"].shape ==
        (3, offsets[-1], 48),
        "Full timing memory inventory",
    )

    for name in TOL:
        require(archive[name].shape[0] == 3, f"Seed axis: {name}")

        if name != "timing_memory":
            require(
                archive[name].shape[1] == 2173,
                f"Recording axis: {name}",
            )

    path = destination / f"{label}.npz"

    with path.open("xb") as handle:
        np.savez(handle, **archive)

    verify_frozen(root)

    report = {
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "manifest_sha256": MANIFEST_SHA,
        "source_sha256": digest(__file__),
        "archive_sha256": digest(path),
        "baseline_sha256": BASELINE_SHA[label],
        "ecgs": len(entries),
        "patients": len(set(patients)),
        "valid_beats": offsets[-1],
        "seeds": [44, 45, 46],
        "baseline_exact_agreement": True,
        "maximum_qrs_conservation_error": maximum_qrs_error,
        "maximum_attention_normalization_error": maximum_attention_error,
        "maximum_staging_residual": maximum_stage_error,
        "elapsed_seconds": time.monotonic() - started,
        "shapes": {
            name: list(archive[name].shape)
            for name in TOL
        },
        "passed": True,
    }

    save_json(destination / f"{label}.json", report)

    print("PASS | Exact original prediction agreement")
    print("PASS | QRS contribution conservation")
    print("PASS | Atrial contribution conservation")
    print("PASS | Temporal contribution conservation")
    print("PASS | Physiological correction composition")
    print("PASS | Native statement readout")
    print("PASS | Staging conservation")
    print("PASS | Frozen artifact integrity")
    print("Maximum QRS residual:", maximum_qrs_error)
    print("Maximum attention residual:", maximum_attention_error)
    print("Maximum staging residual:", maximum_stage_error)
    print("Valid beats:", offsets[-1])
    print("Elapsed seconds:", report["elapsed_seconds"])


def metrics(a, b):
    require(a.shape == b.shape, "Array shape mismatch")
    require(a.dtype == b.dtype, "Array dtype mismatch")

    a, b = a.reshape(-1), b.reshape(-1)

    maximum = total = squares = 0.0
    exact = count = 0

    for start in range(0, len(a), 1000000):
        x = a[start:start + 1000000]
        y = b[start:start + 1000000]

        require(
            np.isfinite(x).all() and np.isfinite(y).all(),
            "Nonfinite internal representation",
        )

        error = np.abs(
            x.astype(np.float64) - y.astype(np.float64)
        )

        maximum = max(maximum, float(error.max()))
        total += float(error.sum())
        squares += float(np.dot(error, error))
        exact += int(np.count_nonzero(x == y))
        count += len(x)

    return {
        "max": maximum,
        "mean": total / count,
        "rmse": (squares / count) ** 0.5,
        "exact_percent": 100 * exact / count,
        "coordinates": count,
    }


def compare(root, destination):
    verify_frozen(root)

    reports = {}

    for label in PLATFORMS:
        report = json.loads(
            (destination / f"{label}.json").read_text()
        )

        require(report["passed"], f"Replay failed: {label}")
        require(report["baseline_exact_agreement"], label)
        require(report["manifest_sha256"] == MANIFEST_SHA, label)
        require(report["source_sha256"] == digest(__file__), label)

        require(
            digest(destination / f"{label}.npz") ==
            report["archive_sha256"],
            f"Internal archive changed: {label}",
        )

        reports[label] = report

    comparisons = {}
    passed = True

    identity = (
        "ecg_id",
        "patient_id",
        "codes",
        "beat_offsets",
        "seeds",
    )

    for left, right in itertools.combinations(PLATFORMS, 2):
        label = f"{left}_vs_{right}"

        print(f"\n=== {label.upper()} ===", flush=True)

        pair = {}

        with np.load(
            destination / f"{left}.npz", allow_pickle=False
        ) as a, np.load(
            destination / f"{right}.npz", allow_pickle=False
        ) as b:

            for name in identity:
                np.testing.assert_array_equal(a[name], b[name])

            for name, tolerance in TOL.items():
                result = metrics(a[name], b[name])

                result["tolerance"] = tolerance
                result["passed"] = result["max"] <= tolerance

                passed = passed and result["passed"]
                pair[name] = result

                status = "PASS" if result["passed"] else "FAIL"

                print(
                    f"{status} | {name:24s} "
                    f"max={result['max']:.12g} "
                    f"rmse={result['rmse']:.12g} "
                    f"exact={result['exact_percent']:.8f}%",
                    flush=True,
                )

        comparisons[label] = pair

    verify_frozen(root)

    report = {
        "verification": "cross_platform_internals_v1",
        "manifest_sha256": MANIFEST_SHA,
        "source_sha256": digest(__file__),
        "platforms": reports,
        "prespecified_internal_absolute_tolerances": TOL,
        "comparisons": comparisons,
        "held_out_inference": False,
        "retraining": False,
        "passed": passed,
    }

    path = destination / "internal_equivalence.json"

    save_json(path, report)

    print("\n=== FINAL REPORT ===")
    print("Report:", path)
    print("SHA256:", digest(path))

    require(passed, "Internal numerical equivalence failed")

    print("PASS | All three platform pairs")
    print("PASS | All internal representation tolerances")
    print("PASS | Exact original inference noninterference")
    print("PASS | FULL INTERNAL NUMERICAL EQUIVALENCE")


if __name__ == "__main__":
    mode = sys.argv[1]
    root = Path(sys.argv[2]).resolve()
    destination = Path(sys.argv[3]).resolve()

    if mode == "replay":
        replay(root, destination, sys.argv[4])
    elif mode == "compare":
        compare(root, destination)
    else:
        raise ValueError(f"Unknown mode: {mode}")
