"""Integrated physiological, beat-variability and rhythm Transformer."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.unified_transformer import beat_variability_inference as c
from experiments.unified_transformer import rhythm_sequence_transformer as r


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/rhythm_summary_inference/v1"
STAT = ROOT / "results/rhythm_sequence_statistics/v1"

ARM = "summary_bce"
SEEDS = (44, 45, 46)
RHYTHM = ("PAC", "PACE", "SARRH", "SBRAD", "AFIB", "STACH")
MAX_BEATS = 33
BATCH = 24


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def equal(actual, expected):
    np.testing.assert_array_equal(actual, expected)


def compare(actual, expected, atol=3e-6):
    actual = np.asarray(actual)
    expected = np.asarray(expected)

    require(actual.shape == expected.shape, "Shape mismatch")
    require(np.isfinite(actual).all(), "Nonfinite actual")
    require(np.isfinite(expected).all(), "Nonfinite reference")

    np.testing.assert_allclose(
        actual, expected, atol=atol, rtol=0
    )

    return float(np.max(np.abs(actual - expected), initial=0))


def verify_file(folder, name):
    manifest = json.loads(
        (folder / "manifest.json").read_text()
    )

    outputs = manifest.get(
        "outputs_sha256", manifest.get("outputs", {})
    )

    path = folder / name

    require(name in outputs, f"Unregistered artifact: {path}")
    require(digest(path) == outputs[name], f"Hash mismatch: {path}")

    return path


def summary_tokens(physical, peaks, summaries, norm):
    """Construct the selected U21 recording-level morphology condition."""

    values = np.asarray(physical, dtype=np.float64)
    peaks = np.asarray(peaks, dtype=np.int64)
    summaries = np.asarray(summaries)

    n = len(values)

    require(values.shape == (n, 12, 2), "Physical morphology")
    require(peaks.shape == (n,), "Timing alignment")
    require(4 <= n <= MAX_BEATS, "Unsupported beat count")
    require(np.isfinite(values).all(), "Nonfinite morphology")
    require(summaries.shape == (12, 11), "Summary dimensions")
    require(np.isfinite(summaries).all(), "Nonfinite summaries")

    center = np.asarray(norm["physical_center"]).reshape(24)
    scale = np.asarray(norm["physical_scale"]).reshape(24)

    gc = np.asarray(norm["context_center"]).reshape(5)
    gs = np.asarray(norm["context_scale"]).reshape(5)

    for a in (center, scale, gc, gs):
        require(np.isfinite(a).all(), "Invalid normalization")

    require((scale > 0).all(), "Physical scale")
    require((gs > 0).all(), "Timing scale")

    rr = np.diff(peaks) / 360.0

    require((rr > 0).all(), "Nonmonotonic timing anchors")

    median_rr = np.median(rr)

    timing = np.array([
        np.log(median_rr),
        np.std(rr) / median_rr,
        np.sqrt(np.mean(np.diff(rr) ** 2)) / median_rr,
        np.min(rr) / median_rr,
        np.mean(rr < 0.8 * median_rr),
    ])

    median = np.median(values.reshape(n, 24), axis=0)

    median = np.clip(
        (np.arcsinh(median / 0.1) - center) / scale,
        -10, 10,
    )

    neutral = np.zeros((MAX_BEATS, 28), dtype=np.float32)

    neutral[:n, :24] = median
    neutral[1:n, 26] = 1
    neutral[:n-1, 27] = 1

    valid = np.arange(MAX_BEATS) < n

    context = np.concatenate([
        summaries.reshape(-1),
        np.clip((timing - gc) / gs, -10, 10),
    ]).astype(np.float32)

    require(context.shape == (137,), "Context dimensions")

    return neutral, context, valid


def selftest():
    norm = {
        "physical_center": np.zeros(24),
        "physical_scale": np.ones(24),
        "context_center": np.zeros(5),
        "context_scale": np.ones(5),
    }

    physical = np.ones((4, 12, 2)) * 0.1
    peaks = np.arange(4) * 360
    summaries = np.ones((12, 11), dtype=np.float32)

    x, context, valid = summary_tokens(
        physical, peaks, summaries, norm
    )

    compare(x[:4, :24], np.full((4, 24), np.arcsinh(1.0)))
    equal(x[4:], np.zeros((29, 28)))
    equal(x[:, 24:26], np.zeros((33, 2)))
    equal(x[:4, 26], [0, 1, 1, 1])
    equal(x[:4, 27], [1, 1, 1, 0])
    equal(valid, np.arange(33) < 4)
    equal(context[:132], np.ones(132))
    compare(context[132:], [0, 0, 0, 1, 0])

    other = summary_tokens(
        physical[::-1], peaks + 123, summaries, norm
    )

    for a, b in zip((x, context, valid), other):
        equal(a, b)

    print("PASS | Analytical summary-token construction")
    print("PASS | Padding and timing-offset invariance")


def hierarchy(probabilities, codes):
    lookup = {code: i for i, code in enumerate(codes)}

    pairs = 0

    for child in codes[71:]:
        parent = child.rsplit("_", 1)[0]

        require(parent in lookup, f"Unknown parent: {child}")

        require(
            np.all(
                probabilities[..., lookup[child]]
                <= probabilities[..., lookup[parent]] + 2e-6
            ),
            f"Parent bound violation: {child}",
        )

        if child.endswith("_AC") and parent + "_OLD" in lookup:
            total = (
                probabilities[..., lookup[child]]
                + probabilities[..., lookup[parent + "_OLD"]]
            )

            compare(total, probabilities[..., lookup[parent]])

            pairs += 1

    require(pairs == 9, "Incorrect hierarchical pair count")


class SummaryTransformer:
    """Frozen integrated ensemble operating directly on fitted ECG tensors."""

    def __init__(self, directory):
        directory = Path(directory)

        saved = torch.load(
            directory / "rhythm_summary_heads.pt",
            map_location="cpu",
            weights_only=True,
        )

        require(
            saved["format"] == "tcg-rhythm-summary-inference-v1",
            "Invalid model format",
        )

        require(tuple(saved["seeds"]) == SEEDS, "Seed mismatch")
        require(tuple(saved["codes"]) == RHYTHM, "Rhythm vocabulary")

        for name, expected in saved["base_files"].items():
            require(
                digest(directory / name) == expected,
                f"Incompatible model: {name}",
            )

        self.prior = c.IntegratedTransformer(directory)

        self.codes = list(self.prior.codes)

        require(len(self.codes) == 92, "Expanded vocabulary")

        self.cols = np.array([
            self.codes.index(code) for code in RHYTHM
        ])

        require((self.cols < 71).all(), "Native rhythm outputs")

        self.other = np.setdiff1d(
            np.arange(92), self.cols
        )

        require(len(self.other) == 86, "Unaffected vocabulary")

        self.norm = saved["normalization"]
        self.heads = []

        for seed in SEEDS:
            head = r.RhythmHead()

            head.load_state_dict(
                saved["states"][seed], strict=True
            )

            self.heads.append(
                head.eval().requires_grad_(False)
            )

    @torch.inference_mode()
    def __call__(self, records):
        records = list(records)

        require(len(records) > 0, "Empty inference batch")

        previous = self.prior(records)

        members = np.asarray(
            previous["members"], dtype=np.float64
        ).copy()

        baseline = np.asarray(
            previous["probabilities"], dtype=np.float64
        ).copy()

        eligible = np.asarray(
            previous["eligible"], dtype=bool
        )

        probabilities = baseline.copy()

        x = np.zeros(
            (len(records), MAX_BEATS, 28), dtype=np.float32
        )

        context = np.zeros(
            (len(records), 137), dtype=np.float32
        )

        valid = np.zeros(
            (len(records), MAX_BEATS), dtype=bool
        )

        idx = np.flatnonzero(eligible)

        if len(idx):
            for i in idx:
                record = records[i]

                physical = c.reconstruct_qrs(
                    record, self.prior.precision
                )

                summaries = c.features(
                    physical,
                    self.prior.convention,
                    self.prior.center,
                    self.prior.scale,
                )

                x[i], context[i], valid[i] = summary_tokens(
                    physical, record[3], summaries, self.norm
                )

            # Recover native physiological logits directly.
            # No archived predictions are used for inference.
            raw = self.prior.base(records)

            logits = (
                np.asarray(raw["native_logits"], dtype=np.float64)
                + np.asarray(raw["corrections"], dtype=np.float64)
            )

            require(
                logits.shape == (3, len(records), 71),
                "Native logit dimensions",
            )

            np.testing.assert_allclose(
                expit(logits[:, :, self.cols]),
                members[:, :, self.cols],
                atol=3e-6,
                rtol=0,
            )

            tx = torch.from_numpy(x[idx])
            tc = torch.from_numpy(context[idx])
            tv = torch.from_numpy(valid[idx])

            for s, head in enumerate(self.heads):
                shift = head(tx, tc, tv).numpy()

                require(
                    shift.shape == (len(idx), len(RHYTHM)),
                    "Rhythm residual dimensions",
                )

                require(
                    np.isfinite(shift).all(),
                    "Nonfinite rhythm residual",
                )

                base = logits[s][np.ix_(idx, self.cols)]

                members[s][np.ix_(idx, self.cols)] = expit(
                    base + shift.astype(np.float64)
                )

            probabilities[np.ix_(idx, self.cols)] = (
                members[:, idx][:, :, self.cols].mean(axis=0)
            )

        equal(
            members[:, :, self.other],
            previous["members"][:, :, self.other],
        )

        equal(
            probabilities[:, self.other],
            baseline[:, self.other],
        )

        equal(
            probabilities[~eligible],
            baseline[~eligible],
        )

        hierarchy(members, self.codes)
        hierarchy(probabilities, self.codes)

        return {
            "members": members,
            "probabilities": probabilities,
            "prior": baseline,
            "eligible": eligible,
            "neutral": x,
            "context": context,
            "valid": valid,
        }


def metrics(target, probabilities, mask):
    columns = np.flatnonzero(mask)

    auc = []
    ap = []

    for j in columns:
        y = target[:, j]

        require(np.unique(y).size == 2, "Unevaluable statement")

        auc.append(roc_auc_score(y, probabilities[:, j]))
        ap.append(average_precision_score(y, probabilities[:, j]))

    return np.mean(auc), np.mean(ap)


def main():
    torch.set_num_threads(2)

    print("=== U21-D | INTEGRATED RHYTHM TRANSFORMER ===")

    selftest()

    require(not OUT.exists(), f"Output already exists: {OUT}")

    base_files = [
        "physiological_model.pt",
        "variability_heads.pt",
        "predictions.npz",
    ]

    sources = [
        verify_file(c.OUT, name)
        for name in base_files
    ]

    heads_path = verify_file(r.OUT, "heads.pt")
    pred_path = verify_file(r.OUT, "predictions.npz")
    stats_path = verify_file(STAT, "macro_intervals.csv")

    sources.extend([heads_path, pred_path, stats_path])

    hashes = {str(path): digest(path) for path in sources}

    intervals = pd.read_csv(stats_path)

    criterion = intervals[
        (intervals["contrast"] == "summary_bce-baseline")
        & (intervals["metric"] == "AP6")
    ]

    require(len(criterion) == 1, "Missing integration contrast")
    require(float(criterion.iloc[0]["lower"]) > 0, "Criterion failed")

    print("PASS | Development integration criterion")

    saved = torch.load(
        heads_path, map_location="cpu", weights_only=True
    )

    require(
        saved["format"] == "tcg-rhythm-sequence-v1",
        "Unexpected source model format",
    )

    require(tuple(saved["seeds"]) == SEEDS, "Source seeds")
    require(tuple(saved["codes"]) == RHYTHM, "Source vocabulary")
    require(saved["max_beats"] == MAX_BEATS, "Maximum beats")

    require(
        saved["base_sha256"] == digest(
            c.OUT / "physiological_model.pt"
        ),
        "Source physiological model mismatch",
    )

    prior = read(c.OUT / "predictions.npz")
    reference = read(pred_path)

    for key in ("ecg_id", "patient_id", "codes", "target", "eligible"):
        equal(prior[key], reference[key])

    arms = reference["arms"].astype(str).tolist()

    arm = arms.index(ARM)
    base_arm = arms.index("baseline")

    compare(
        reference["probabilities"][base_arm],
        prior["probabilities"],
    )

    print("PASS | U20 and U21 prediction alignment")

    (
        frame, ids, patient, fold, tr, de, dev,
        eligible, native_codes, native_cols, target,
        x, neutral, context, valid, q, order, normalization,
    ) = r.prepare({})

    dev = np.asarray(dev, dtype=int)

    require(len(dev) == 2173, "Development cohort size")

    equal(ids[dev], reference["ecg_id"])
    equal(patient[dev], reference["patient_id"])
    equal(eligible[dev], reference["eligible"])
    equal(target[dev], reference["target"][:, :71])
    equal(native_codes, reference["codes"][:71])

    wanted_x = neutral[dev].copy()
    wanted_context = context[dev].copy()
    wanted_valid = valid[dev].copy()

    del x, neutral, context, valid

    for key in (
        "physical_center", "physical_scale",
        "context_center", "context_scale",
    ):
        compare(
            saved["normalization"][key],
            normalization[key],
        )

    print("PASS | Training-only normalization reproduction")

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".u21d-", dir=OUT.parent
    ) as temp:

        work = Path(temp) / "bundle"
        work.mkdir()

        base_hashes = {}

        for name in base_files[:2]:
            src = c.OUT / name

            shutil.copy2(src, work / name)

            require(
                digest(work / name) == digest(src),
                "Model copy integrity",
            )

            base_hashes[name] = digest(src)

        torch.save({
            "format": "tcg-rhythm-summary-inference-v1",
            "seeds": list(SEEDS),
            "codes": list(RHYTHM),
            "normalization": saved["normalization"],
            "base_files": base_hashes,
            "states": {
                seed: saved["states"][seed][ARM]
                for seed in SEEDS
            },
            "selection": "exploratory_development_AP6",
        }, work / "rhythm_summary_heads.pt")

        model = SummaryTransformer(work)

        equal(model.codes, reference["codes"])

        print("PASS | Three integrated rhythm heads")

        all_members = []
        all_probabilities = []
        all_prior = []

        errors = {
            "neutral": 0.0,
            "context": 0.0,
            "prior": 0.0,
            "rhythm_members": 0.0,
            "probabilities": 0.0,
        }

        for start in range(0, len(dev), BATCH):
            stop = min(start + BATCH, len(dev))

            indices = dev[start:stop]

            records = []

            for i in indices:
                row = frame.iloc[i]
                path = Path(row.archive)

                require(
                    digest(path) == row.sha256,
                    f"Fitted tensor hash mismatch: {path}",
                )

                j = int(order[i])

                peaks = q["qrs_samples"][
                    q["offsets"][j]:q["offsets"][j+1]
                ]

                records.append(
                    c.read_record(path, int(ids[i]), peaks)
                )

            actual = model(records)

            sl = slice(start, stop)

            mask = reference["eligible"][sl]

            equal(actual["eligible"], mask)

            errors["neutral"] = max(
                errors["neutral"],
                compare(
                    actual["neutral"][mask],
                    wanted_x[sl][mask],
                ),
            )

            errors["context"] = max(
                errors["context"],
                compare(
                    actual["context"][mask],
                    wanted_context[sl][mask],
                ),
            )

            equal(
                actual["valid"][mask],
                wanted_valid[sl][mask],
            )

            errors["prior"] = max(
                errors["prior"],
                compare(
                    actual["prior"],
                    prior["probabilities"][sl],
                ),
            )

            errors["rhythm_members"] = max(
                errors["rhythm_members"],
                compare(
                    actual["members"][:, :, model.cols],
                    reference["member_rhythm_probabilities"][
                        arm, :, sl, :
                    ],
                    atol=5e-6,
                ),
            )

            errors["probabilities"] = max(
                errors["probabilities"],
                compare(
                    actual["probabilities"],
                    reference["probabilities"][arm, sl],
                    atol=5e-6,
                ),
            )

            all_members.append(actual["members"])
            all_probabilities.append(actual["probabilities"])
            all_prior.append(actual["prior"])

            if stop % 480 == 0 or stop == len(dev):
                print(
                    f"Verified {stop}/{len(dev)} recordings",
                    flush=True,
                )

        members = np.concatenate(all_members, axis=1)
        probabilities = np.concatenate(all_probabilities)
        previous = np.concatenate(all_prior)

        equal(
            probabilities[:, model.other],
            previous[:, model.other],
        )

        hierarchy(members, model.codes)
        hierarchy(probabilities, model.codes)

        y = reference["target"]
        supported = reference["supported_native"].astype(bool)

        if supported.shape == (71,):
            supported = np.r_[supported, np.zeros(21, dtype=bool)]

        require(supported.shape == (92,), "Support dimensions")
        require(supported.sum() == 35, "Supported vocabulary")

        evaluable = (y.sum(0) > 0) & (y.sum(0) < len(y))

        require(evaluable.sum() == 83, "Evaluable vocabulary")

        native = np.arange(92) < 71
        rhythm = np.isin(model.codes, RHYTHM)

        scopes = {
            "supported35": supported,
            "native71": native,
            "additional12": evaluable & ~native,
            "evaluable83": evaluable,
            "rhythm6": rhythm,
        }

        rows = []

        for scope, mask in scopes.items():
            for name, scores in (
                ("U20", previous),
                ("U21", probabilities),
                ("archived_U21", reference["probabilities"][arm]),
            ):
                auroc, ap = metrics(y, scores, mask)

                rows.append({
                    "scope": scope,
                    "model": name,
                    "AUROC": auroc,
                    "AP": ap,
                })

        results = pd.DataFrame(rows)

        print("\n=== INTEGRATED PERFORMANCE ===")
        print(results.to_string(index=False))

        print("\n=== MAXIMUM NUMERICAL ERRORS ===")
        print(json.dumps(errors, indent=2))

        np.savez_compressed(
            work / "predictions.npz",
            ecg_id=reference["ecg_id"],
            patient_id=reference["patient_id"],
            codes=reference["codes"],
            target=y,
            eligible=reference["eligible"],
            supported_native=supported[:71],
            seeds=np.array(SEEDS),
            member_probabilities=members,
            probabilities=probabilities,
            previous_probabilities=previous,
        )

        results.to_csv(work / "metrics.csv", index=False)

        for name, expected in hashes.items():
            require(
                digest(name) == expected,
                f"Original artifact changed: {name}",
            )

        manifest = {
            "git_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "source_sha256": digest(Path(__file__)),
            "selection": ARM,
            "development_selected": True,
            "inputs_sha256": hashes,
            "outputs_sha256": {
                path.name: digest(path)
                for path in work.iterdir()
                if path.is_file()
            },
            "maximum_errors": errors,
            "statements": 92,
            "evaluable": 83,
            "held_out_access": False,
        }

        (work / "manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )

        require(not OUT.exists(), "Output collision")
        work.rename(OUT)

    print("PASS | Independent fitted-tensor rhythm inference")
    print("PASS | All 92 statement outputs")
    print("PASS | PVC and 85 other outputs unchanged")
    print("PASS | Nine hierarchical stage pairs")
    print("PASS | Original artifacts unchanged")
    print("PASS | No retraining or held-out evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
