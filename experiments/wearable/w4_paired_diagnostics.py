"""W4-A: paired clinical and smartwatch diagnostic score agreement."""

import argparse
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.signal import resample_poly
from wfdb.processing import xqrs_detect

from experiments.wearable import simultaneous_watch as w1
from experiments.wearable import w3_device_benchmark as w3
from experiments.representation import variable_lead_ssl as u2
from experiments.optimization import extraction_compression as fit
from reproducibility.provenance import run

ROOT = Path.cwd()
SOURCE = Path(__file__).resolve()

U2 = Path(
    "results/u2_variable_lead_ssl_v1/"
    "930a7328b95496120a8d"
)

TENSORS = Path("results/hyp_twelve_lead_v1/tensors")

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
SEEDS = (42, 43, 44, 45, 46)

ARMS = ("clinical_native", "clinical_128", "watch")
MODELS = ("frozen", "variable")

CONTRASTS = (
    ("sampling", 1, 0),
    ("device", 2, 1),
    ("total", 2, 0),
)

FS = 360
DRAWS = 10000


def cohort(stage):
    data = pd.read_csv(w1.DATA / "alignment.csv")

    assert len(data) == 647

    df = data[
        data.alignment_reliable.astype(str)
        .str.lower().eq("true")
    ].copy()

    keys = ["participant", "watch_record", "reference_record"]

    assert len(df) == 601
    assert df.participant.nunique() == 32
    assert not df.duplicated(keys).any()

    previous = pd.read_csv(
        w1.OUT / "window_metrics.csv"
    )

    assert set(map(tuple, previous[keys].to_numpy())) == (
        set(map(tuple, df[keys].to_numpy()))
    )

    df = df.sort_values(
        ["participant", "condition", "watch_record"]
    ).reset_index(drop=True)

    df["pair_id"] = np.arange(len(df))

    if stage == "pilot":
        participants = sorted([
            pid for pid, group in df.groupby("participant")
            if set(group.condition) == {
                "pre_exercise", "post_exercise"
            }
        ])

        selected = np.random.default_rng(42).choice(
            participants, 8, replace=False
        )

        df = (
            df[df.participant.isin(selected)]
            .groupby(["participant", "condition"])
            .head(1)
        )

        assert len(df) == 16

    print("PASS | Original W1 reliable cohort")
    print("Windows:", len(df))
    print("Participants:", df.participant.nunique())

    return df


@lru_cache(maxsize=2)
def reference(participant, record):
    x, fs = w1.read_lead(participant, record)
    assert fs == 500
    return x


def aligned(row):
    ref = reference(row.participant, row.reference_record)

    watch, fs = w1.read_lead(
        row.participant, row.watch_record
    )

    assert fs == 128

    begin = int(row.offset_sample_500hz)

    # Select an identical central ten-second interval on both clocks.
    lo = max(0, (-begin * 128 + 499) // 500)

    hi = min(
        len(watch) - 1280,
        ((len(ref) - 5000 - begin) * 128) // 500,
    )

    # Multiples of 32 watch samples correspond exactly to
    # multiples of 125 clinical samples.
    first = (lo + 31) // 32
    last = hi // 32

    if first > last:
        raise ValueError("Insufficient aligned ten-second interval")

    start_watch = 32 * ((first + last) // 2)
    start_ref = begin + start_watch * 125 // 32

    assert start_ref >= 0

    x = ref[start_ref:start_ref + 5000]
    y = watch[start_watch:start_watch + 1280]

    assert len(x) == 5000
    assert len(y) == 1280

    # Anti-alias the clinical signal to the smartwatch bandwidth.
    control = resample_poly(x, 32, 125)

    assert len(control) == 1280

    return (
        [(x, 500), (control, 128), (y, 128)],
        start_ref,
        start_watch,
    )


def extract(signal, fs, center, scale, path):
    x = w3.preprocess(signal, fs)

    assert x.shape == (3600,)
    assert np.isfinite(x).all()

    # Use the original detector to preserve training compatibility.
    peaks = np.asarray(
        xqrs_detect(x, fs=FS, verbose=False),
        dtype=int,
    )

    peaks = peaks[
        (peaks >= 90) & (peaks + 198 <= len(x))
    ]

    n = len(peaks)

    if not 1 <= n <= 33:
        raise ValueError(f"Unsupported beat count: {n}")

    tensor = np.empty((1, n, 10, 3))
    baseline = np.empty((1, n))
    rmse = np.empty(n)

    fallbacks = 0

    for j, peak in enumerate(peaks):
        beat = x[peak-90:peak+198]

        _, result = fit.timed_fit(beat, "A2")

        if not result["converged"]:
            fallbacks += 1
            _, result = fit.timed_fit(beat, "base")

        if not result["converged"]:
            raise RuntimeError(f"Nonconverged fit: beat {j}")

        p = np.asarray(result["params"])

        assert p.shape == (31,)
        assert np.isfinite(p).all()

        tensor[0, j] = (
            p[:30].reshape(5, 3, 2)
            .transpose(0, 2, 1)
            .reshape(10, 3)
        )

        baseline[0, j] = p[30]
        rmse[j] = result["rmse_mV"]

        np.testing.assert_allclose(
            fit.rms(fit.waveform(p) - beat),
            rmse[j] * 1000,
            atol=.01, rtol=1e-5,
        )

    assert (tensor[..., 2] > 0).all()

    # Encode only the physically observed lead.
    raw = u2.ac.encode_beats(tensor, baseline)[:, 0]

    z = (raw - center[0]) / scale[0]

    clipped = float(np.mean(np.abs(z) > 10))

    features = np.clip(z, -10, 10).astype(np.float32)

    assert features.shape == (n, 40)
    assert np.isfinite(features).all()

    np.savez_compressed(
        path,
        tensor=tensor,
        baseline_mV=baseline,
        rmse_mV=rmse,
        qrs_samples=peaks,
        features=features,
        sampling_hz=FS,
        lead="I",
    )

    return features, {
        "beats": n,
        "fallbacks": fallbacks,
        "median_rmse_uV": 1000 * np.median(rmse),
        "clipped_fraction": clipped,
    }


def load_model(strategy, seed):
    if strategy == "frozen":
        file = u2.SOURCE / f"C_ssl_seed{seed}.pt"
    else:
        file = U2 / f"variable_seed{seed}.pt"

    checkpoint = torch.load(
        file, map_location="cpu", weights_only=True
    )

    assert checkpoint["seed"] == seed

    expected = (
        "C_ssl" if strategy == "frozen" else "variable"
    )

    assert checkpoint["strategy"] == expected

    model = u2.VariableLead().cpu()

    model.load_state_dict(
        checkpoint["state_dict"], strict=True
    )

    return model.requires_grad_(False).eval()


@torch.inference_mode()
def predict(model, features, absent=np.nan):
    result = []

    for start in range(0, len(features), 32):
        batch = features[start:start + 32]

        n = max(map(len, batch))

        x = np.full(
            (len(batch), n, 12, 40),
            absent, dtype=np.float32,
        )

        x[:, :, 0] = 0

        valid = np.zeros(
            (len(batch), n), dtype=bool
        )

        for i, z in enumerate(batch):
            x[i, :len(z), 0] = z
            valid[i, :len(z)] = True

        logits, attention = model(
            torch.from_numpy(x),
            torch.from_numpy(valid),
            (0,),
        )

        p = logits.sigmoid().numpy()

        assert np.isfinite(p).all()
        assert (attention[..., 1:] == 0).all()

        result.append(p)

    return np.concatenate(result)


def verification_ids():
    with np.load(
        U2 / "frozen_confirm_ensemble.npz",
        allow_pickle=False,
    ) as z:

        assert len(z["ecg_id"]) == 2146

        index = np.linspace(0, 2145, 8, dtype=int)

        return z["ecg_id"][index], index


def verify(strategy, seed, model, center, scale):
    ids, index = verification_ids()

    features = []

    for ecg in ids:
        x, baseline = u2.ac.geo.read_tensor(
            TENSORS / f"tcg12_{ecg}.npz", int(ecg)
        )

        z = u2.ac.encode_beats(x, baseline)

        z = np.clip(
            (z - center) / scale, -10, 10
        ).astype(np.float32)

        features.append(z[:, 0])

    actual = predict(model, features)

    # Missing leads must be completely isolated.
    np.testing.assert_allclose(
        actual,
        predict(model, features, absent=0.),
        atol=1e-7, rtol=0,
    )

    with np.load(
        U2 / f"{strategy}_confirm_ensemble.npz",
        allow_pickle=False,
    ) as z:

        np.testing.assert_array_equal(
            z["ecg_id"][index], ids
        )

        assert tuple(z["classes"]) == CLASSES
        assert tuple(z["seeds"]) == SEEDS

        lead = list(z["configs"]).index("I")

        expected = z["seed_probabilities"][
            SEEDS.index(seed), lead, index
        ]

    np.testing.assert_allclose(
        actual, expected,
        atol=2e-4, rtol=0,
    )

    print("PASS | PTB-XL lead-I reproduction", strategy, seed)


def statistics(df, probabilities, out):
    rng = np.random.default_rng(42)

    rows = []

    for m, model in enumerate(MODELS):
        for contrast, candidate, reference in CONTRASTS:

            a = probabilities[m, candidate]
            b = probabilities[m, reference]

            delta = a - b

            for i, row in enumerate(df.itertuples()):
                for j, label in enumerate(CLASSES):

                    rows.append({
                        "pair_id": row.pair_id,
                        "participant": row.participant,
                        "condition": row.condition,
                        "model": model,
                        "contrast": contrast,
                        "class": label,
                        "absolute_difference": abs(delta[i, j]),
                        "signed_difference": delta[i, j],
                        "discordant_05": float(
                            (a[i, j] >= .5) != (b[i, j] >= .5)
                        ),
                    })

    data = pd.DataFrame(rows)
    data.to_csv(out / "window_score_agreement.csv", index=False)

    cols = [
        "absolute_difference",
        "signed_difference",
        "discordant_05",
    ]

    macro = data.groupby(
        [
            "pair_id", "participant", "condition",
            "model", "contrast",
        ],
        as_index=False,
    )[cols].mean()

    macro["class"] = "MACRO"

    data = pd.concat([data, macro], ignore_index=True)

    summary = []

    for key, group in data.groupby(
        ["model", "contrast", "class"]
    ):

        # Participants, rather than windows, receive equal weight.
        patient = group.groupby("participant")[cols].mean()

        ix = rng.integers(
            0, len(patient),
            size=(DRAWS, len(patient)),
        )

        for metric in cols:
            x = patient[metric].to_numpy()

            draws = x[ix].mean(1)

            lo, hi = np.quantile(draws, [.025, .975])

            summary.append({
                "model": key[0],
                "contrast": key[1],
                "class": key[2],
                "metric": metric,
                "participants": len(patient),
                "estimate": x.mean(),
                "lower_95": lo,
                "upper_95": hi,
            })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        out / "participant_bootstrap.csv", index=False
    )

    primary = macro[
        macro.contrast == "total"
    ].groupby(
        ["participant", "model"]
    ).absolute_difference.mean().unstack()

    difference = (
        primary["variable"] - primary["frozen"]
    ).to_numpy()

    ix = rng.integers(
        0, len(difference),
        size=(DRAWS, len(difference)),
    )

    lo, hi = np.quantile(
        difference[ix].mean(1), [.025, .975]
    )

    primary_result = pd.DataFrame([{
        "contrast": "variable_minus_frozen_total_MAE",
        "participants": len(difference),
        "delta": difference.mean(),
        "lower_95": lo,
        "upper_95": hi,
    }])

    primary_result.to_csv(
        out / "primary_contrast.csv", index=False
    )

    exercise = macro.groupby(
        ["participant", "condition", "model", "contrast"]
    )[cols].mean().reset_index()

    exercise.to_csv(
        out / "participant_exercise.csv", index=False
    )

    print("=== W4-A | MACRO SCORE DIFFERENCE ===")

    print(
        summary[
            (summary["class"] == "MACRO")
            & (summary.metric == "absolute_difference")
        ].round(6).to_string(index=False)
    )

    print("=== W4-A | PRIMARY PAIRED CONTRAST ===")
    print(primary_result.round(6).to_string(index=False))


def worker(stage, out):
    torch.set_num_threads(1)

    df = cohort(stage)

    out.mkdir(parents=True, exist_ok=False)

    cache = out / "tensors"
    cache.mkdir()

    with np.load(u2.CACHE, allow_pickle=False) as z:
        center = z["center"]
        scale = z["scale"]

    assert center.shape == scale.shape == (12, 40)
    assert (scale > 0).all()

    # Verify all model checkpoints before costly extraction.
    for strategy in MODELS:
        for seed in SEEDS:
            model = load_model(strategy, seed)
            verify(strategy, seed, model, center, scale)

    del model

    complete = []
    encoded = [[] for _ in ARMS]
    qc = []

    for number, row in enumerate(df.itertuples(), 1):

        features = []

        try:
            signals, ref_start, watch_start = aligned(row)

        except Exception as exc:
            qc.append({
                "pair_id": row.pair_id,
                "participant": row.participant,
                "arm": "alignment",
                "status": "failed",
                "error": str(exc),
            })

            continue

        for arm, (signal, fs) in zip(ARMS, signals):

            fields = {
                "pair_id": row.pair_id,
                "participant": row.participant,
                "condition": row.condition,
                "arm": arm,
                "reference_start": ref_start,
                "watch_start": watch_start,
            }

            try:
                z, quality = extract(
                    signal, fs, center, scale,
                    cache / f"{row.pair_id:04d}_{arm}.npz",
                )

                features.append(z)

                qc.append({
                    **fields, **quality,
                    "status": "success",
                })

            except Exception as exc:
                qc.append({
                    **fields,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        if len(features) == 3:
            complete.append(row.pair_id)

            for j in range(3):
                encoded[j].append(features[j])

        if number % 10 == 0 or number == len(df):
            print(
                f"EXTRACTED {number}/{len(df)} "
                f"| complete pairs={len(complete)}",
                flush=True,
            )

        # Preserve partial quality results throughout extraction.
        pd.DataFrame(qc).to_csv(
            out / "extraction_quality.csv", index=False
        )

    quality = pd.DataFrame(qc)

    quality.to_csv(
        out / "extraction_quality.csv", index=False
    )

    assert complete, "No complete paired recordings"

    selected = df.set_index("pair_id").loc[
        complete
    ].reset_index()

    seed_predictions = np.empty(
        (2, 5, 3, len(selected), 5),
        dtype=np.float32,
    )

    for m, strategy in enumerate(MODELS):
        for k, seed in enumerate(SEEDS):
            model = load_model(strategy, seed)

            for j in range(3):
                seed_predictions[m, k, j] = predict(
                    model, encoded[j]
                )

    probabilities = seed_predictions.mean(axis=1)

    np.savez_compressed(
        out / "prediction_agreement.npz",
        pair_id=selected.pair_id.to_numpy(),
        participant=selected.participant.to_numpy(dtype=str),
        condition=selected.condition.to_numpy(dtype=str),
        classes=np.array(CLASSES),
        seeds=np.array(SEEDS),
        models=np.array(MODELS),
        arms=np.array(ARMS),
        seed_probabilities=seed_predictions,
        probabilities=probabilities,
    )

    selected.to_csv(out / "complete_pairs.csv", index=False)

    print("=== W4-A | EXTRACTION COVERAGE ===")
    print("Requested:", len(df))
    print("Complete:", len(selected))
    print("Participants:", selected.participant.nunique())
    print(quality.groupby(["arm", "status"]).size().to_string())

    statistics(selected, probabilities, out)

    if stage == "pilot":
        assert len(selected) >= 14, "Pilot coverage gate failed"

    print("PASS | Frozen diagnostic score agreement")
    print("PASS | No diagnostic labels used")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage", choices=["pilot", "full"],
        required=True,
    )

    parser.add_argument(
        "--output", type=Path, required=True,
    )

    parser.add_argument("--worker", action="store_true")

    args = parser.parse_args()

    if args.worker:
        worker(args.stage, args.output)
        return

    df = cohort(args.stage)

    inputs = [
        SOURCE,
        SOURCE.parent / "W4A.md",
        w1.DATA / "alignment.csv",
        w1.OUT / "window_metrics.csv",
        u2.CACHE,
    ]

    for model in MODELS:
        inputs.append(
            U2 / f"{model}_confirm_ensemble.npz"
        )

        for seed in SEEDS:
            inputs.append(
                u2.SOURCE / f"C_ssl_seed{seed}.pt"
                if model == "frozen"
                else U2 / f"variable_seed{seed}.pt"
            )

    ids, _ = verification_ids()

    inputs.extend([
        TENSORS / f"tcg12_{ecg}.npz"
        for ecg in ids
    ])

    for row in df.itertuples():
        for record in (
            row.reference_record, row.watch_record
        ):
            for suffix in (".hea", ".dat"):
                inputs.append(
                    w1.DATA / row.participant / (record + suffix)
                )

    inputs = sorted(set(inputs), key=str)

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", str(SOURCE),
            "--stage", args.stage,
            "--output", str(args.output),
            "--worker",
        ],
        inputs,
        [args.output],
        "results/_provenance",
        seeds=[42],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
