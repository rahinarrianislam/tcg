"""GEV8-B: frozen matched external waveform inference."""

import argparse
import datetime
import gc
import json
import subprocess
import sys
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

from scipy.signal import resample_poly

from experiments.benchmarks import matched_waveform as wf
from experiments.commercial_benchmarks import m9_public_clinical as m9
from experiments.external_validation import georgia_reference as ref
from reproducibility.provenance import run, sha256


TCG = Path(
    "results/gev7_coverage_v1/"
    "20261228_193828_814937/inference"
)

WAVE = Path(
    "results/matched_waveform_v1/"
    "38480abf8eef3854dfbd"
)

DEEP_REFERENCE = Path(
    "results/m9_public_clinical_v1/"
    "20261228_022209/deep_full/predictions.npz"
)

DOC = Path("experiments/external_validation/protocols/GEV8B.md")

ARCHITECTURES = ("xresnet101", "inception1d")
SEEDS = (42, 43, 44, 45, 46)

DEEP_SHA = (
    "247fa9b57dfc1f8ea2c968302a8e88cf6"
    "bbe0ba48f61a75468b8fa47d19568a4"
)

DEEP_REV = "59ebac74eb13096e711fe7605658b7b7d66cf7b0"


def locked_cohort():
    """Determine common technical eligibility without labels."""

    cohort = json.loads(
        (TCG / "cohort.json").read_text()
    )

    ids = cohort["included_ids"]

    assert len(ids) == len(set(ids)) == 10333

    headers = {
        p.stem: p for p in ref.ROOT.rglob("*.hea")
    }

    assert len(headers) == 10344

    accepted = []
    excluded = []

    for record in ids:
        path = headers[record]

        with path.open() as f:
            fields = f.readline().split()

        assert fields[0] == record

        leads = int(fields[1])
        fs = float(fields[2].split("/")[0])
        samples = int(fields[3])

        if (leads, fs, samples) != (12, 500, 5000):
            excluded.append({
                "record": record,
                "leads": leads,
                "sampling_hz": fs,
                "samples": samples,
            })
            continue

        accepted.append(record)

    assert accepted

    return accepted, excluded, headers


def ptb_reference():
    path = WAVE / "xresnet101_12lead_ensemble.npz"

    with np.load(path, allow_pickle=False) as z:
        ids = z["ecg_id"].copy()

        assert len(ids) == len(set(ids)) == 2146
        assert tuple(z["classes"]) == tuple(wf.CLASSES)
        assert tuple(z["seeds"]) == SEEDS

    df = m9.cohort()

    np.testing.assert_array_equal(
        ids, df.ecg_id.to_numpy()
    )

    return ids, df


def load_ptb_waveforms(ids, temporary):
    cache = WAVE / "waveforms.npy"
    identity = WAVE / "waveform_ids.npy"

    if cache.exists() and identity.exists():
        cache_ids = np.load(identity, allow_pickle=False)
        assert len(cache_ids) == len(set(cache_ids))

        lookup = {
            int(key): i for i, key in enumerate(cache_ids)
        }

        x = np.load(
            cache, mmap_mode="r", allow_pickle=False
        )

        assert x.shape == (len(cache_ids), 12, 1000)

        return np.asarray(
            x[[lookup[int(key)] for key in ids]],
            dtype=np.float32,
        )

    destination = temporary / "ptb_waveforms"
    destination.mkdir()

    return wf.prepare_waveforms(
        pd.DataFrame({"ecg_id": ids}),
        destination,
    )


def read_georgia(path):
    """Read raw signals using the existing canonical lead order."""

    x, header = wfdb.rdsamp(str(path.with_suffix("")))

    assert x.shape == (5000, 12)
    assert header["fs"] == 500
    assert np.isfinite(x).all()
    assert all(u.lower() == "mv" for u in header["units"])

    names = [n.upper() for n in header["sig_name"]]

    assert len(set(names)) == 12

    order = [names.index(n) for n in wf.LEADS]

    return x[:, order]


@torch.inference_mode()
def waveform_predict(model, bank, mean, std):
    model.eval()
    predictions = []

    for start in range(0, len(bank), 64):
        x = np.asarray(
            bank[start:start + 64],
            dtype=np.float32,
        ).copy()

        x -= mean
        x /= std

        p = torch.sigmoid(
            model(torch.from_numpy(x).to(wf.DEVICE))
        ).cpu().numpy()

        assert np.isfinite(p).all()

        predictions.append(p)

    return np.concatenate(predictions)


def waveform_models(ptb, georgia, ptb_ids, ids, out):
    norm = WAVE / "normalization_12lead.npz"

    with np.load(norm, allow_pickle=False) as z:
        mean = z["mean"]
        std = z["std"]

        assert tuple(z["leads"]) == tuple(wf.LEADS)
        assert mean.shape == std.shape == (1, 12, 1)
        assert np.isfinite(mean).all()
        assert np.isfinite(std).all()
        assert (std > 0).all()

    for name in ARCHITECTURES:
        model_name = f"{name}_12lead"

        reference_scores = []
        external_scores = []

        for seed in SEEDS:
            prefix = WAVE / "checkpoints" / f"{model_name}_{seed}"

            model = wf.network(name, 12).to(wf.DEVICE)

            state = torch.load(
                prefix.with_suffix(".pt"),
                map_location="cpu",
                weights_only=True,
            )

            model.load_state_dict(state, strict=True)

            p = waveform_predict(model, ptb, mean, std)

            with np.load(
                prefix.with_suffix(".npz"),
                allow_pickle=False,
            ) as z:
                np.testing.assert_array_equal(z["ecg_id"], ptb_ids)

                expected = z["probabilities"]

                np.testing.assert_allclose(
                    p, expected, atol=2e-4, rtol=0,
                )

                error = float(np.max(np.abs(p - expected)))

            print(
                "PASS | PTB-XL reproduction",
                model_name, seed,
                "max_error", error,
                flush=True,
            )

            reference_scores.append(p)

            external = waveform_predict(
                model, georgia, mean, std
            )

            assert external.shape == (len(ids), 5)

            external_scores.append(external)

            print(
                "INFERRED |", model_name, seed,
                len(ids), "recordings",
                flush=True,
            )

            del model, state
            gc.collect()

            if wf.DEVICE.type == "mps":
                torch.mps.empty_cache()

        p = np.stack(reference_scores)

        with np.load(
            WAVE / f"{model_name}_ensemble.npz",
            allow_pickle=False,
        ) as z:
            np.testing.assert_allclose(
                p.astype(float).mean(axis=0),
                z["probabilities"],
                atol=2e-4, rtol=0,
            )

        external = np.stack(external_scores)

        np.savez_compressed(
            out / f"{model_name}.npz",
            record_id=np.asarray(ids),
            classes=np.asarray(wf.CLASSES),
            seeds=np.asarray(SEEDS),
            seed_probabilities=external,
            probabilities=external.astype(float).mean(axis=0),
        )

        print("SAVED |", model_name)


def deep_predict(bank, processor, power, model):
    factor, peaks = m9.preprocess_deep(
        bank, processor, power, verify=False
    )

    predictions = []

    for start in range(0, len(bank), 8):
        x = np.asarray(
            bank[start:start + 8], dtype=np.float32
        ).transpose(0, 2, 1).copy()

        x *= 1 / 0.0048

        p = m9.predict(
            model, x, 77, torch.device("cpu")
        )

        predictions.append(p)

        if start % 1024 == 0:
            print(
                "DeepECG inference",
                min(start + 8, len(bank)),
                "/", len(bank),
                flush=True,
            )

    native = np.concatenate(predictions)

    assert native.shape == (len(bank), 77)
    assert np.isfinite(native).all()

    return native, {
        "spectral_factor": float(factor),
        "noise_peaks_hz": [
            [float(a), float(b)] for a, b in peaks
        ],
    }


def deep_model(df, georgia, ids, temporary, out):
    repo, weight, _, labels = m9.paths("deep")

    repo, weight = Path(repo), Path(weight)

    assert sha256(weight) == DEEP_SHA

    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    assert revision == DEEP_REV

    m9.validate_mapping("deep", labels)

    assert set(m9.CROSSWALKS["deep"]) == {"CD", "HYP"}

    sys.path.insert(0, str(repo))

    from utils.ecg_signal_processor import ECGSignalProcessor

    processor = ECGSignalProcessor(fs=250, ref_lead=0)

    power = m9.constant(
        repo / "utils/constants.py", "PTBXL_POWER_RATIO"
    )

    device = torch.device("cpu")

    model = torch.jit.load(
        str(weight), map_location=device
    )
    model.eval()

    def mapped(native):
        return np.column_stack([
            native[:, [labels.index(s) for s in names]].max(axis=1)
            for names in m9.CROSSWALKS["deep"].values()
        ])

    bank = np.lib.format.open_memmap(
        temporary / "deep_ptb.npy",
        mode="w+",
        dtype=np.float64,
        shape=(len(df), 2500, 12),
    )

    for i, filename in enumerate(df.filename_hr):
        bank[i] = m9.read_ecg(filename)[::2]

    native, ptb_config = deep_predict(
        bank, processor, power, model
    )

    with np.load(DEEP_REFERENCE, allow_pickle=False) as z:
        np.testing.assert_array_equal(
            z["ecg_id"], df.ecg_id.to_numpy()
        )
        np.testing.assert_array_equal(
            z["native_labels"], labels
        )
        np.testing.assert_array_equal(
            z["classes"], list(m9.CROSSWALKS["deep"])
        )
        np.testing.assert_allclose(
            native, z["native_probabilities"],
            atol=2e-4, rtol=0,
        )
        np.testing.assert_allclose(
            mapped(native), z["probabilities"],
            atol=2e-4, rtol=0,
        )

    print("PASS | Full original DeepECG reproduction")

    del bank, native
    gc.collect()

    (temporary / "deep_ptb.npy").unlink()

    native, external_config = deep_predict(
        georgia, processor, power, model
    )

    np.savez_compressed(
        out / "DeepECG_SL.npz",
        record_id=np.asarray(ids),
        classes=np.asarray(list(m9.CROSSWALKS["deep"])),
        native_labels=np.asarray(labels),
        native_probabilities=native,
        probabilities=mapped(native),
    )

    (out / "DeepECG_SL_configuration.json").write_text(
        json.dumps({
            "checkpoint_sha256": DEEP_SHA,
            "source_revision": revision,
            "crosswalk": m9.CROSSWALKS["deep"],
            "ptb_preprocessing": ptb_config,
            "georgia_preprocessing": external_config,
        }, indent=2)
    )

    print("SAVED | DeepECG_SL")


def inference(out):
    torch.set_num_threads(1)

    assert tuple(m9.LEADS) == tuple(wf.LEADS)

    ids, excluded, headers = locked_cohort()
    ptb_ids, df = ptb_reference()

    out.mkdir(parents=True, exist_ok=False)

    (out / "cohort.json").write_text(
        json.dumps({
            "record_ids": ids,
            "additional_exclusions": excluded,
            "original_TCG_cohort": 10333,
        }, indent=2)
    )

    print("=== GEV8-B | FROZEN COMPARATOR INFERENCE ===")
    print("Common cohort:", len(ids))
    print("Additional technical exclusions:", len(excluded))
    print("Waveform device:", wf.DEVICE)

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temporary = Path(tmp)

        waveform = np.lib.format.open_memmap(
            temporary / "waveform.npy",
            mode="w+", dtype=np.float32,
            shape=(len(ids), 12, 1000),
        )

        deep = np.lib.format.open_memmap(
            temporary / "deep.npy",
            mode="w+", dtype=np.float64,
            shape=(len(ids), 2500, 12),
        )

        for i, record in enumerate(ids):
            x = read_georgia(headers[record])

            waveform[i] = resample_poly(
                x, 1, 5, axis=0
            ).T

            deep[i] = x[::2]

            if (i + 1) % 1000 == 0:
                print(
                    f"Prepared {i + 1}/{len(ids)}",
                    flush=True,
                )

        waveform.flush()
        deep.flush()

        ptb = load_ptb_waveforms(ptb_ids, temporary)

        waveform_models(
            ptb, waveform, ptb_ids, ids, out
        )

        del ptb, waveform
        gc.collect()

        (temporary / "waveform.npy").unlink()

        deep_model(df, deep, ids, temporary, out)

        del deep
        gc.collect()

    (out / "DONE.txt").write_text("PASS\n")

    print("PASS | All original comparators reproduced")
    print("PASS | Matched external inference completed")
    print("PASS | No diagnostic labels accessed")
    print("DONE |", out)


def launch():
    repo, weight, _, _ = m9.paths("deep")
    repo = Path(repo)

    ptb_ids, df = ptb_reference()

    inputs = [
        TCG / "cohort.json",
        ref.ROOT,
        DOC,
        DEEP_REFERENCE,
        Path(weight),
        *sorted((repo / "utils").rglob("*.py")),
        WAVE / "normalization_12lead.npz",
        m9.DATA / "ptbxl_database.csv",
        *[
            WAVE / f"{name}_12lead_ensemble.npz"
            for name in ARCHITECTURES
        ],
        *[
            WAVE / "checkpoints" / f"{name}_12lead_{seed}.{ext}"
            for name in ARCHITECTURES
            for seed in SEEDS
            for ext in ("pt", "npz")
        ],
    ]

    for filename in df.filename_hr:
        base = m9.DATA / filename
        inputs.extend([
            base.with_suffix(".hea"),
            base.with_suffix(".dat"),
        ])

    cache = WAVE / "waveforms.npy"
    identity = WAVE / "waveform_ids.npy"

    if cache.exists() and identity.exists():
        inputs.extend([cache, identity])
    else:
        metadata = pd.read_csv(
            wf.DATA / "ptbxl_database.csv",
            index_col="ecg_id",
        )

        inputs.append(wf.DATA / "ptbxl_database.csv")

        for key in ptb_ids:
            row = metadata.loc[key]
            low = wf.DATA / row.filename_lr
            high = wf.DATA / row.filename_hr

            base = (
                low if low.with_suffix(".hea").exists()
                else high
            )

            inputs.extend([
                base.with_suffix(".hea"),
                base.with_suffix(".dat"),
            ])

    out = Path("results/gev8b_comparators_v1") / (
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.external_validation.georgia_comparators",
            "--out", str(out),
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir="results/_provenance/gev8b",
        seeds=list(SEEDS),
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is None:
        launch()
    else:
        inference(args.out)
