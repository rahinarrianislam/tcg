"""Frozen ECGFounder and DeepECG inference on the matched PTB-XL cohort."""

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.interpolate import interp1d

from reproducibility.provenance import run

ROOT = Path.cwd()
DATA = ROOT / "ptb-xl/1.0.3"
EXT = Path.home() / "tcg-external-models"

REFERENCE = (
    ROOT / 'results/self_supervised_learning/C_ssl_ensemble.npz'
)

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]

CROSSWALKS = {
    "founder": {
        "CD": [
            "RIGHT BUNDLE BRANCH BLOCK",
            "INCOMPLETE RIGHT BUNDLE BRANCH BLOCK",
            "LEFT BUNDLE BRANCH BLOCK",
            "INCOMPLETE LEFT BUNDLE BRANCH BLOCK",
            "LEFT ANTERIOR FASCICULAR BLOCK",
            "LEFT POSTERIOR FASCICULAR BLOCK",
            "BIFASCICULAR BLOCK",
            "RBBB AND LEFT ANTERIOR FASCICULAR BLOCK",
            "RBBB AND LEFT POSTERIOR FASCICULAR BLOCK",
            "NONSPECIFIC INTRAVENTRICULAR CONDUCTION DELAY",
            "NONSPECIFIC INTRAVENTRICULAR BLOCK",
            "WITH 1ST DEGREE AV BLOCK",
            "WITH PROLONGED AV CONDUCTION",
            "WITH COMPLETE HEART BLOCK",
            "WITH 2ND DEGREE AV BLOCK MOBITZ I",
            "WITH 2:1 AV CONDUCTION",
            "WOLFF-PARKINSON-WHITE",
        ],
        "HYP": [
            "LEFT VENTRICULAR HYPERTROPHY",
            "RIGHT VENTRICULAR HYPERTROPHY",
            "LEFT ATRIAL ENLARGEMENT",
            "RIGHT ATRIAL ENLARGEMENT",
            "BIATRIAL ENLARGEMENT",
            "BIVENTRICULAR HYPERTROPHY",
        ],
        "MI": [
            "SEPTAL INFARCT", "ANTERIOR INFARCT",
            "LATERAL INFARCT", "ANTEROSEPTAL INFARCT",
            "ANTEROLATERAL INFARCT", "INFERIOR INFARCT",
            "INFERIOR-POSTERIOR INFARCT", "POSTERIOR INFARCT",
            "ACUTE MI / STEMI", "ACUTE MI",
        ],
        "NORM": ["NORMAL ECG"],
        "STTC": [
            "NONSPECIFIC T WAVE ABNORMALITY",
            "NONSPECIFIC ST ABNORMALITY",
            "NONSPECIFIC ST AND T WAVE ABNORMALITY",
            "WITH REPOLARIZATION ABNORMALITY",
            "WITH QRS WIDENING AND REPOLARIZATION ABNORMALITY",
        ],
    },
    "deep": {
        "CD": [
            "Left bundle branch block",
            "Right bundle branch block",
            "Nonspecific intraventricular conduction delay",
            "1st degree AV block",
            "Left anterior fascicular block",
            "Left posterior fascicular block",
            "2nd degree AV block - mobitz 1",
            "2nd degree AV block - mobitz 2",
            "Third Degree AV Block",
            "Wolff-Parkinson-White (Pre-excitation syndrome)",
        ],
        "HYP": [
            "Left ventricular hypertrophy",
            "Right ventricular hypertrophy",
            "Left atrial enlargement",
            "Right atrial enlargement",
            "Bi-atrial enlargement",
        ],
    },
}


def cohort():
    with np.load(REFERENCE, allow_pickle=False) as a:
        ids = a["ecg_id"].astype(int)
        patients = a["patient_id"]

    metadata = pd.read_csv(
        DATA / "ptbxl_database.csv",
        usecols=["ecg_id", "patient_id", "strat_fold", "filename_hr"],
    ).set_index("ecg_id")

    assert metadata.index.is_unique
    df = metadata.loc[ids].reset_index()

    assert len(df) == 2146
    assert df.patient_id.nunique() == 1917
    assert (df.strat_fold == 9).all()
    np.testing.assert_array_equal(df.patient_id, patients)

    return df


def read_ecg(filename):
    x, meta = wfdb.rdsamp(str(DATA / filename))

    assert x.shape == (5000, 12), x.shape
    assert meta["fs"] == 500
    assert [x.upper() for x in meta["sig_name"]] == LEADS
    assert all(x.lower() == "mv" for x in meta["units"])
    assert np.isfinite(x).all()

    return x


def constant(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise ValueError(f"Missing constant: {name}")


def paths(model):
    repo = EXT / (
        "ECGFounder" if model == "founder" else "DeepECG_Docker"
    )
    weight = Path(
        (EXT / f"{model}_checkpoint.txt").read_text().strip()
    )

    assert weight.is_file()

    if model == "founder":
        source = [
            repo / "net1d.py",
            repo / "ptbxl_eval.py",
            repo / "tasks.txt",
        ]
        labels = [
            s.strip() for s in source[-1].read_text().splitlines()
            if s.strip()
        ]
        assert len(labels) == 150
    else:
        source = [
            repo / "utils/ecg_signal_processor.py",
            repo / "utils/log_config.py",
            repo / "utils/constants.py",
            repo / "utils/files_handler.py",
            repo / "utils/analysis_pipeline.py",
            repo / "models/efficientnet_wrapper.py",
            repo / "models/manifest.json",
        ]
        labels = constant(source[2], "ECG_PATTERNS")
        assert len(labels) == 77

    assert len(labels) == len(set(labels))

    return repo, weight, source, labels


def validate_mapping(model, labels):
    for superclass, names in CROSSWALKS[model].items():
        missing = set(names) - set(labels)
        assert not missing, (superclass, missing)

    print("PASS | Native label ordering and crosswalk")


def founder_features(x, vendor_class):
    # Match the upstream PTB-XL evaluation path.
    ds = vendor_class.__new__(vendor_class)
    x = ds.z_score_normalization(x.T)
    x = ds.resample_unequal(x, 500, 5000)
    return x.astype(np.float32)


def load_founder(repo, weight):
    sys.path.insert(0, str(repo))
    from net1d import Net1D

    # Import only the dataset class, not the upstream evaluation script.
    tree = ast.parse((repo / "ptbxl_eval.py").read_text())
    node = next(
        x for x in tree.body
        if isinstance(x, ast.ClassDef)
        and x.name == "PTBXL_Dataset"
    )
    ns = {
        "torch": torch, "pd": pd, "np": np,
        "wfdb": wfdb, "json": json, "interp1d": interp1d,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]),
                 str(repo / "ptbxl_eval.py"), "exec"), ns)

    model = Net1D(
        in_channels=12, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16, stride=2, groups_width=16,
        verbose=False, use_bn=False, use_do=False,
        n_classes=150,
    )

    # Restrict deserialization to the verified released checkpoint
    # and explicitly recognized NumPy metadata types.
    import hashlib

    with weight.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()

    assert digest == (
        "ee199f3781f4ae1f732973267f003da0"
        "a759ea12bddb0dd28a77faa60aca7997"
    ), "Unexpected ECGFounder checkpoint hash"

    core = np._core if hasattr(np, "_core") else np.core

    permitted = {
        "numpy.core.multiarray.scalar": core.multiarray.scalar,
        "numpy._core.multiarray.scalar": core.multiarray.scalar,
        "numpy.core.multiarray._reconstruct":
            core.multiarray._reconstruct,
        "numpy._core.multiarray._reconstruct":
            core.multiarray._reconstruct,
        "numpy.dtype": np.dtype,
        "numpy.ndarray": np.ndarray,
    }

    required = torch.serialization.get_unsafe_globals_in_checkpoint(
        weight
    )

    unknown = set(required) - set(permitted)
    assert not unknown, f"Unrecognized checkpoint globals: {unknown}"

    allowed = [(permitted[name], name) for name in required]

    allowed.extend([
        type(np.dtype(name))
        for name in (
            "bool", "float16", "float32", "float64",
            "int8", "int16", "int32", "int64",
            "uint8", "uint16", "uint32", "uint64",
        )
    ])

    print("PASS | Checkpoint SHA256")
    print("ALLOWLIST |", sorted(required))

    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(
            weight, map_location="cpu", weights_only=True
        )
    model.load_state_dict(checkpoint["state_dict"], strict=True)

    model.eval()
    model.requires_grad_(False)

    print("PASS | All ECGFounder weights matched exactly")

    return model, ns["PTBXL_Dataset"]


def preprocess_deep(bank, processor, power, verify=False):
    # Reproduce the vendor's cohort-level preprocessing in bounded memory.
    reference = None

    if verify:
        frame = pd.DataFrame({
            "ecg_path": [str(i) for i in range(len(bank))],
            "ecg_signal": [x.copy() for x in bank],
        })
        frame = processor.scale_ecg_signals(frame, power)
        frame = processor.clean_and_process_ecg_leads(
            frame, max_workers=1
        )
        reference = np.stack(
            frame["ecg_signal"].tolist()
        ).astype(np.float32)

    _, spectrum = processor.plot_mean_spectrum(bank[:, :, 0])
    factor = power / processor.compute_average_spectral_power(spectrum)
    assert np.isfinite(factor) and factor > 0

    for i in range(len(bank)):
        bank[i] = processor.adjust_spectral_power(bank[i], factor)

    peaks = processor.detect_peaks_with_sliding_window(
        bank[:, :, 0], window_size=5, std_threshold=5
    )

    ranges = []

    if peaks:
        for lead in range(12):
            crossings = processor.find_crossings_for_peaks(
                bank[:, :, lead], peak_ranges=peaks
            )
            ranges.append(processor.widen_ranges(crossings))

        for i in range(len(bank)):
            for lead in range(12):
                bank[i, :, lead] = processor.flatten_fft_peak(
                    bank[i, :, lead].astype(np.float32), ranges[lead]
                ).astype(np.float32)

    if verify:
        np.testing.assert_allclose(
            np.asarray(bank, dtype=np.float32),
            reference,
            rtol=1e-5,
            atol=1e-5,
        )
        print("PASS | Official DeepECG preprocessing reproduced")

    return float(factor), peaks


@torch.inference_mode()
def predict(model, features, classes, device):
    x = torch.from_numpy(
        np.ascontiguousarray(features, dtype=np.float32)
    ).to(device)

    y = torch.sigmoid(model(x)).cpu().numpy()

    assert y.shape == (len(x), classes)
    assert np.isfinite(y).all()
    assert ((y >= 0) & (y <= 1)).all()

    return y


def inference(args, out):
    torch.set_num_threads(1)
    repo, weight, source, labels = paths(args.model)
    validate_mapping(args.model, labels)

    df = cohort()

    if args.stage == "pilot":
        df = df.iloc[:16].copy()

    out.mkdir(parents=True, exist_ok=False)

    manifest = {
        "model": args.model,
        "stage": args.stage,
        "checkpoint": str(weight),
        "source_revision": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "crosswalk": CROSSWALKS[args.model],
        "aggregation": "maximum native score",
        "cohort": len(df),
    }

    (out / "protocol.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    predictions = []
    started = time.monotonic()

    if args.model == "founder":
        model, vendor = load_founder(repo, weight)

        device = torch.device(args.device)

        model.to(device)

        for i in range(0, len(df), args.batch_size):
            block = df.iloc[i:i + args.batch_size]

            x = np.stack([
                founder_features(read_ecg(f), vendor)
                for f in block.filename_hr
            ])

            predictions.append(
                predict(model, x, 150, device)
            )

            if i % (args.batch_size * 16) == 0:
                print("INFERENCE", i + len(block), "/", len(df),
                      flush=True)

    else:
        sys.path.insert(0, str(repo))
        from utils.ecg_signal_processor import ECGSignalProcessor

        processor = ECGSignalProcessor(fs=250, ref_lead=0)
        power = constant(
            repo / "utils/constants.py", "PTBXL_POWER_RATIO"
        )

        device = torch.device("cpu")

        model = torch.jit.load(str(weight), map_location=device)
        model.eval()

        with tempfile.TemporaryDirectory(dir=out) as tmp:
            bank = np.lib.format.open_memmap(
                Path(tmp) / "signals.npy",
                mode="w+",
                dtype=np.float64,
                shape=(len(df), 2500, 12),
            )

            for i, filename in enumerate(df.filename_hr):
                bank[i] = read_ecg(filename)[::2]

            factor, peaks = preprocess_deep(
                bank, processor, power,
                verify=args.stage == "pilot",
            )

            manifest["spectral_factor"] = factor
            manifest["noise_peaks_hz"] = [
                [float(a), float(b)] for a, b in peaks
            ]

            for i in range(0, len(df), args.batch_size):
                x = np.asarray(
                    bank[i:i + args.batch_size],
                    dtype=np.float32,
                ).transpose(0, 2, 1).copy()

                x *= 1 / 0.0048

                predictions.append(
                    predict(model, x, 77, device)
                )

                if i % (args.batch_size * 16) == 0:
                    print("INFERENCE", min(i + len(x), len(df)),
                          "/", len(df), flush=True)

            del bank

    native = np.concatenate(predictions)

    assert native.shape == (len(df), len(labels))

    mapping = CROSSWALKS[args.model]

    scores = np.column_stack([
        native[:, [labels.index(s) for s in names]].max(axis=1)
        for names in mapping.values()
    ])

    np.savez_compressed(
        out / "predictions.npz",
        ecg_id=df.ecg_id.to_numpy(),
        patient_id=df.patient_id.to_numpy(),
        native_labels=np.asarray(labels),
        native_probabilities=native,
        classes=np.asarray(list(mapping)),
        probabilities=scores,
    )

    manifest["device"] = str(device)
    manifest["elapsed_seconds"] = time.monotonic() - started

    (out / "protocol.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print("PASS | Frozen inference")
    print("Native output shape:", native.shape)
    print("Mapped output shape:", scores.shape)
    print("Elapsed minutes:", manifest["elapsed_seconds"] / 60)
    print("PASS | No diagnostic labels accessed")
    print("DONE |", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   choices=["founder", "deep"])
    p.add_argument("--stage", required=True,
                   choices=["pilot", "full"])
    p.add_argument("--device", default="cpu",
                   choices=["cpu", "mps"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()

    if args.worker:
        inference(args, args.output)
        return

    df = cohort()
    if args.stage == "pilot":
        df = df.iloc[:16]

    repo, weight, source, labels = paths(args.model)
    validate_mapping(args.model, labels)

    inputs = [
        REFERENCE,
        DATA / "ptbxl_database.csv",
        weight,
        ROOT / "experiments/commercial_benchmarks/protocols/M9.md",
        *source,
    ]

    for filename in df.filename_hr:
        inputs.extend([
            DATA / (filename + ".hea"),
            DATA / (filename + ".dat"),
        ])

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.commercial_benchmarks.m9_public_clinical",
            *sys.argv[1:], "--worker",
        ],
        inputs,
        [args.output],
        "results/_provenance",
        seeds=[],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
