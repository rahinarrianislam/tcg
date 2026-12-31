"""Independent fitted-tensor inference for the U20 physiological Transformer."""

import itertools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.unified_transformer import beat_variability as u
from experiments.unified_transformer import physiological_inference as m
from experiments.unified_transformer import verify_physiological_inference as v

from experiments.unified_transformer.archived_studies.v1.atrial_morphology import (
    u12a as atrial,
)

ROOT = u.ROOT
SOURCE = u.OUT

QRS = Path.home() / "tcg-runs/r2c3e1.CxSDbG/qrs.npz"

OUT = ROOT / "results/beat_variability_inference/v1"

QRS_SHA = (
    "fce87c17565468f31feeabcb854a804979414f4bc644fbdc4b2091beeefca972"
)

SEEDS = (44, 45, 46)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def compare(name, actual, expected, atol=2e-6, rtol=0):
    actual = np.asarray(actual)
    expected = np.asarray(expected)

    require(
        actual.shape == expected.shape,
        f"{name}: shape mismatch",
    )

    require(
        np.isfinite(actual).all()
        and np.isfinite(expected).all(),
        f"{name}: nonfinite values",
    )

    np.testing.assert_allclose(
        actual, expected,
        atol=atol, rtol=rtol,
        err_msg=name,
    )

    return float(np.max(np.abs(actual-expected)))


def read_record(path, ecg_id, peaks):
    reader = getattr(m, "read_record", None)

    if reader is None:
        reader = getattr(v, "read_record", None)

    require(callable(reader), "U19 tensor reader unavailable")

    return reader(path, int(ecg_id), peaks)


def reconstruct_qrs(record, precision):
    """Recover physical QRS span and RMS from fitted CDF components."""

    _, x, _, peaks = record

    x = np.asarray(x)

    require(
        x.shape == (12, 10, 3, len(peaks)),
        "Fitted tensor dimensions",
    )

    block = x.transpose(3, 0, 1, 2)

    times = atrial.T[
        (atrial.T >= -80)
        & (atrial.T <= 80)
    ]

    _, wave = atrial.decode(block, times)

    qrs = wave[..., times >= -60]

    reference = wave[
        ..., times < -60
    ].mean(-1, keepdims=True)

    values = np.stack([
        np.ptp(qrs, axis=-1),
        np.sqrt(
            np.mean((qrs-reference)**2, axis=-1)
        ),
    ], axis=-1)

    values = values.astype(np.dtype(precision))

    require(
        values.shape == (len(peaks), 12, 2)
        and np.isfinite(values).all(),
        "Physical QRS measurements",
    )

    return values


def aggregate(values, convention):
    """Compute the five historical U17 morphology summaries."""

    x = np.asarray(values).astype(
        np.dtype(convention["arithmetic"])
    )

    require(
        x.ndim == 3
        and x.shape[1:] == (12, 2)
        and len(x) >= 4,
        "Morphology eligibility",
    )

    require(np.isfinite(x).all(), "Invalid QRS values")

    median = np.median(x, axis=0)

    iqr = (
        np.quantile(x, .75, axis=0)
        - np.quantile(x, .25, axis=0)
    )

    deviation = np.abs(x-median)

    mad_mode = convention["mad"]

    if mad_mode == "median":
        mad = np.median(deviation, axis=0)
    elif mad_mode == "mean":
        mad = np.mean(deviation, axis=0)
    else:
        mad = 1.4826*np.median(deviation, axis=0)

    if convention["maximum"] == "median_deviation":
        maximum = deviation.max(axis=0)
    else:
        maximum = np.ptp(x, axis=0)

    change = np.abs(np.diff(x, axis=0))

    mode = convention["successive"]

    if mode == "mean":
        successive = change.mean(axis=0)
    elif mode == "median":
        successive = np.median(change, axis=0)
    elif mode == "rms":
        successive = np.sqrt(
            np.mean(change**2, axis=0)
        )
    else:
        successive = change.max(axis=0)

    return np.concatenate([
        median, iqr, mad, maximum, successive,
    ], axis=-1).astype(np.float64)


def features(values, convention, center, scale):
    raw = np.arcsinh(
        aggregate(values, convention)/.1
    )

    count = np.full(
        (12, 1), np.log(len(values))
    )

    raw = np.concatenate([raw, count], axis=-1)

    return np.clip(
        (raw-center)/scale,
        -10, 10,
    ).astype(np.float32)


def recover_convention(qrs, order, archive, train):
    """Recover numerical conventions using training measurements only.

    No diagnostic outcomes or development performance are used
    to select a numerical convention.
    """

    offsets = qrs["offsets"]
    physical = qrs["values_mV"]

    sample = train[
        np.linspace(
            0, len(train)-1, min(96, len(train)),
            dtype=int,
        )
    ]

    expected = np.concatenate([
        archive[name][sample]
        for name in u.FEATURES
    ], axis=-1)

    blocks = [
        physical[
            offsets[order[i]]:offsets[order[i]+1]
        ]
        for i in sample
    ]

    choices = itertools.product(
        sorted(set(["float64", physical.dtype.name])),
        ["median", "mean", "scaled_median"],
        ["median_deviation", "range"],
        ["mean", "median", "rms", "maximum"],
    )

    best = None

    for arithmetic, mad, maximum, successive in choices:
        convention = {
            "arithmetic": arithmetic,
            "mad": mad,
            "maximum": maximum,
            "successive": successive,
        }

        actual = np.stack([
            aggregate(block, convention)
            for block in blocks
        ])

        error = float(np.max(
            np.abs(actual-expected)
            / (2e-7 + 1e-6*np.abs(expected))
        ))

        if best is None or error < best[0]:
            best = (error, convention)

    error, convention = best

    print("Recovered aggregation:", convention)
    print("Scaled numerical error:", error)

    require(
        error <= 1,
        "Historical morphology convention not reproduced",
    )

    return convention


class IntegratedTransformer:
    """U19 ensemble plus independently computed PVC variability evidence."""

    def __init__(self, directory):
        directory = Path(directory)

        base = directory / "physiological_model.pt"
        head = directory / "variability_heads.pt"

        saved = torch.load(
            head,
            map_location="cpu",
            weights_only=True,
        )

        require(
            saved["format"] == "tcg-integrated-variability-v1",
            "Bundle format",
        )

        require(
            tuple(saved["seeds"]) == SEEDS,
            "Ensemble members",
        )

        require(
            v.digest(base) == saved["base_sha256"],
            "Physiological checkpoint hash",
        )

        self.base = m.PhysiologicalEnsemble.from_checkpoint(base)

        self.codes = list(self.base.codes)

        require(
            self.codes == saved["codes"]
            and len(self.codes) == 92,
            "Statement vocabulary",
        )

        self.pvc = self.codes.index("PVC")

        self.center = saved["center"].numpy()
        self.scale = saved["scale"].numpy()

        require(
            self.center.shape == self.scale.shape == (12, 11)
            and np.isfinite(self.center).all()
            and np.isfinite(self.scale).all()
            and (self.scale > 0).all(),
            "Variability normalization",
        )

        self.convention = saved["convention"]
        self.precision = saved["physical_precision"]

        self.heads = []

        for seed in SEEDS:
            net = u.VariabilityHead()

            net.load_state_dict(
                saved["states"][seed],
                strict=True,
            )

            self.heads.append(
                net.eval().requires_grad_(False)
            )

    @torch.inference_mode()
    def __call__(self, records):

        base = self.base(records)

        members = np.asarray(base["members"]).copy()

        logits = (
            np.asarray(
                base["native_logits"],
                dtype=np.float64,
            )
            + np.asarray(
                base["corrections"],
                dtype=np.float64,
            )
        )

        eligible = np.array([
            len(record[3]) >= 4
            for record in records
        ])

        idx = np.flatnonzero(eligible)

        measurements = [
            reconstruct_qrs(record, self.precision)
            for record in records
        ]

        if len(idx):
            x = np.stack([
                features(
                    measurements[i],
                    self.convention,
                    self.center,
                    self.scale,
                )
                for i in idx
            ])

            for seed, head in enumerate(self.heads):
                shift = head(
                    torch.from_numpy(x)
                ).numpy().astype(np.float64)

                members[seed, idx, self.pvc] = expit(
                    logits[seed, idx, self.pvc] + shift
                )

        untouched = np.arange(92) != self.pvc

        np.testing.assert_array_equal(
            members[:, :, untouched],
            base["members"][:, :, untouched],
        )

        np.testing.assert_array_equal(
            members[:, ~eligible],
            base["members"][:, ~eligible],
        )

        require(
            np.isfinite(members).all()
            and ((members >= 0) & (members <= 1)).all(),
            "Invalid integrated probabilities",
        )

        scores = np.asarray(base["enhanced"]).copy()
        scores[idx, self.pvc] = members[:, idx, self.pvc].mean(0)

        return {
            "probabilities": scores,
            "members": members,
            "eligible": eligible,
            "measurements": measurements,
            "baseline": base["enhanced"],
        }


def selftest():
    values = np.broadcast_to(
        np.arange(1., 5.)[:, None, None],
        (4, 12, 2),
    ).copy()

    convention = {
        "arithmetic": "float64",
        "mad": "median",
        "maximum": "median_deviation",
        "successive": "mean",
    }

    result = aggregate(values, convention)

    expected = np.tile(
        np.repeat([2.5, 1.5, 1., 1.5, 1.], 2),
        (12, 1),
    )

    compare(
        "Analytical aggregation",
        result, expected,
        atol=1e-12,
    )

    print("PASS | Analytical morphology aggregation")


def verify(work, hashes):
    hashes[QRS] = v.digest(QRS)

    require(
        hashes[QRS] == QRS_SHA,
        "Historical QRS archive hash",
    )

    qrs = v.read(QRS)

    np.testing.assert_array_equal(
        qrs["features"].astype(str),
        ["QRS_span_mV", "QRS_rms_mV"],
    )

    np.testing.assert_array_equal(
        np.char.upper(qrs["leads"].astype(str)),
        np.char.upper(atrial.LEADS),
    )

    (
        frame, ids, patients, fold,
        train, dev, tr, de,
        eligible, codes, target,
        standardized, center, scale,
    ) = u.prepare(hashes)

    qorder = v.align(qrs["ecg_id"], ids)

    np.testing.assert_array_equal(
        qrs["fold"][qorder], fold
    )

    counts = np.diff(qrs["offsets"])[qorder]

    np.testing.assert_array_equal(
        counts, frame.beats.to_numpy()
    )

    require(
        len(qrs["values_mV"]) == 197012,
        "Physical QRS anchor inventory",
    )

    morph = u.read(u.MORPH, hashes)
    mi = v.align(morph["ecg_id"], ids)

    aligned_morph = {
        name: morph[name][mi]
        for name in u.FEATURES
    }

    convention = recover_convention(
        qrs, qorder, aligned_morph, tr
    )

    print("\n=== ALL HISTORICAL MORPHOLOGY FEATURES ===")

    offsets = qrs["offsets"]
    physical = qrs["values_mV"]

    max_feature = 0.

    for n, i in enumerate(
        np.flatnonzero(eligible), 1
    ):
        j = qorder[i]

        values = physical[offsets[j]:offsets[j+1]]

        expected = np.concatenate([
            aligned_morph[name][i]
            for name in u.FEATURES
        ], axis=-1)

        compare(
            "Historical morphology aggregation",
            aggregate(values, convention),
            expected,
            atol=2e-7, rtol=1e-6,
        )

        x = features(
            values, convention, center, scale
        )

        max_feature = max(
            max_feature,
            compare(
                "Historical standardized features",
                x, standardized[i],
                atol=5e-5,
            )
        )

        if n % 4000 == 0:
            print("Verified morphology:", n, flush=True)

    print("Maximum standardized error:", max_feature)
    print("PASS | Complete U17 morphology archive reproduction")

    manifest_path = SOURCE / "manifest.json"
    hashes[manifest_path] = v.digest(manifest_path)

    manifest = json.loads(manifest_path.read_text())

    require(
        manifest["U20C_recommended"],
        "U20 promotion criterion not satisfied",
    )

    for name in ("heads.pt", "predictions.npz"):
        path = SOURCE/name
        hashes[path] = v.digest(path)

        require(
            hashes[path] == manifest["outputs"][name],
            f"U20 artifact hash: {name}",
        )

    trained = torch.load(
        SOURCE/"heads.pt",
        map_location="cpu",
        weights_only=True,
    )

    np.testing.assert_array_equal(
        trained["center"].numpy(), center
    )

    np.testing.assert_array_equal(
        trained["scale"].numpy(), scale
    )

    require(
        tuple(trained["seeds"]) == SEEDS
        and tuple(trained["features"]) == u.FEATURES,
        "Trained head schema",
    )

    base = u.BASE/"model.pt"
    hashes[base] = v.digest(base)

    require(
        hashes[base] == trained["base_sha256"],
        "Original physiological bundle hash",
    )

    shutil.copy2(
        base, work/"physiological_model.pt"
    )

    torch.save(
        {
            "format": "tcg-integrated-variability-v1",
            "base_sha256": hashes[base],
            "codes": trained["codes"],
            "seeds": list(SEEDS),
            "center": trained["center"],
            "scale": trained["scale"],
            "physical_precision": physical.dtype.name,
            "convention": convention,
            "states": {
                seed: trained["states"][seed]["real"]
                for seed in SEEDS
            },
        },
        work/"variability_heads.pt",
    )

    engine = IntegratedTransformer(work)

    print("PASS | Integrated checkpoint restoration")

    timing = u.read(u.TIMING, hashes)
    ti = v.align(timing["ecg_id"], ids)

    np.testing.assert_array_equal(
        timing["patient_id"][ti], patients
    )

    reference = v.read(SOURCE/"predictions.npz")

    ri = v.align(
        reference["ecg_id"], ids[dev]
    )

    np.testing.assert_array_equal(
        reference["patient_id"][ri],
        patients[dev],
    )

    np.testing.assert_array_equal(
        reference["codes"].astype(str),
        engine.codes,
    )

    np.testing.assert_array_equal(
        reference["target"][ri, :71],
        target[dev],
    )

    np.testing.assert_array_equal(
        reference["eligible"][ri],
        eligible[dev],
    )

    arm = reference["arms"].astype(str).tolist()

    real = arm.index("real")
    baseline = arm.index("baseline")

    p_ref = reference["probabilities"][real, ri]
    p_base = reference["probabilities"][baseline, ri]

    pvc_ref = reference["member_PVC"][real][:, ri]

    output = []
    member_output = []

    errors = dict.fromkeys(
        ["physical", "baseline", "members", "probabilities"],
        0.,
    )

    print("\n=== INDEPENDENT DEVELOPMENT INFERENCE ===")

    for start in range(0, len(dev), 24):
        ix = dev[start:start+24]

        records = []

        for i in ix:
            row = frame.iloc[i]

            path = ROOT/Path(row.archive).expanduser()

            require(
                v.digest(path) == row.sha256,
                f"Fitted tensor checksum: {ids[i]}",
            )

            j = ti[i]
            a, b = timing["offsets"][j:j+2]

            peaks = timing["qrs_samples"][a:b]

            k = qorder[i]
            c, d = offsets[k:k+2]

            np.testing.assert_array_equal(
                qrs["qrs_samples"][c:d], peaks
            )

            records.append(
                read_record(path, ids[i], peaks)
            )

        result = engine(records)

        end = start+len(ix)

        for i, values in zip(ix, result["measurements"]):
            j = qorder[i]

            expected = physical[
                offsets[j]:offsets[j+1]
            ]

            errors["physical"] = max(
                errors["physical"],
                compare(
                    "Decoded QRS measurements",
                    values, expected,
                    atol=2e-7, rtol=1e-6,
                ),
            )

        errors["baseline"] = max(
            errors["baseline"],
            compare(
                "U19 baseline",
                result["baseline"],
                p_base[start:end],
                atol=5e-6,
            ),
        )

        errors["members"] = max(
            errors["members"],
            compare(
                "PVC member probabilities",
                result["members"][:, :, engine.pvc],
                pvc_ref[:, start:end],
                atol=5e-5,
            ),
        )

        errors["probabilities"] = max(
            errors["probabilities"],
            compare(
                "Integrated U20 probabilities",
                result["probabilities"],
                p_ref[start:end],
                atol=5e-5,
            ),
        )

        output.append(result["probabilities"])
        member_output.append(result["members"])

        if end % 480 == 0 or end == len(dev):
            print(
                f"Verified {end}/{len(dev)} ECGs",
                flush=True,
            )

    p = np.concatenate(output)
    members = np.concatenate(member_output, axis=1)

    untouched = np.arange(92) != engine.pvc

    compare(
        "Other 91 statement outputs",
        p[:, untouched],
        p_base[:, untouched],
        atol=5e-6,
    )

    pairs = 0

    for j, code in enumerate(engine.codes[71:], 71):
        if not code.endswith("_AC"):
            continue

        parent = code[:-3]
        old = parent+"_OLD"

        if old not in engine.codes:
            continue

        k = engine.codes.index(old)
        h = engine.codes.index(parent)

        compare(
            "Hierarchical probability conservation",
            members[:, :, j]+members[:, :, k],
            members[:, :, h],
            atol=1e-10,
        )

        pairs += 1

    require(pairs == 9, "Stage pair inventory")

    y = reference["target"][ri].astype(bool)
    pvc = engine.pvc

    auc = roc_auc_score(y[:, pvc], p[:, pvc])
    ap = average_precision_score(y[:, pvc], p[:, pvc])

    expected_ap = average_precision_score(
        y[:, pvc], p_ref[:, pvc]
    )

    require(
        abs(ap-expected_ap) < 1e-3,
        "PVC performance reproduction",
    )

    print("\n=== FINAL INTEGRATED RESULTS ===")
    print("PVC AUROC:", f"{auc:.6f}")
    print("PVC AP:", f"{ap:.6f}")

    print("\nMaximum absolute errors:")
    print(json.dumps(errors, indent=2))

    np.savez_compressed(
        work/"predictions.npz",
        ecg_id=ids[dev],
        patient_id=patients[dev],
        codes=np.asarray(engine.codes),
        target=y,
        eligible=eligible[dev],
        member_probabilities=members,
        probabilities=p,
    )

    require(
        all(v.digest(path) == sha
            for path, sha in hashes.items()),
        "Input artifacts changed",
    )

    return {
        "development_ecgs": len(dev),
        "development_patients": len(np.unique(patients[dev])),
        "outputs": 92,
        "member_scores": int(members.size),
        "PVC_AUROC": float(auc),
        "PVC_AP": float(ap),
        "aggregation_convention": convention,
        "max_standardized_error": max_feature,
        "max_inference_errors": errors,
        "hierarchical_pairs": pairs,
    }


def predict(paths):
    proof = json.loads(
        (OUT/"manifest.json").read_text()
    )

    for name in (
        "physiological_model.pt",
        "variability_heads.pt",
    ):
        require(
            v.digest(OUT/name) == proof["outputs_sha256"][name],
            f"Bundle checksum: {name}",
        )

    engine = IntegratedTransformer(OUT)

    for name in paths:
        path = Path(name)

        with np.load(path, allow_pickle=False) as z:
            ecg_id = int(z["ecg_id"].item())
            peaks = z["qrs_samples"]

        record = read_record(path, ecg_id, peaks)

        result = engine([record])

        print(json.dumps({
            "ecg_id": ecg_id,
            "variability_eligible": bool(result["eligible"][0]),
            "scores": dict(zip(
                engine.codes,
                result["probabilities"][0].tolist(),
            )),
        }, allow_nan=False))


def main():
    torch.set_num_threads(2)

    selftest()

    if "--selftest" in sys.argv:
        return

    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        require(len(sys.argv) > 2, "Specify fitted tensors")
        predict(sys.argv[2:])
        return

    require(
        not OUT.exists(),
        f"Existing results preserved: {OUT}",
    )

    hashes = {}

    for module in (u, m, v, atrial):
        path = Path(module.__file__).resolve()
        hashes[path] = v.digest(path)

    path = Path(__file__).resolve()
    hashes[path] = v.digest(path)

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=OUT.parent
    ) as temporary:

        work = Path(temporary)/"v1"
        work.mkdir()

        report = verify(work, hashes)

        report["git"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()

        report["scope"] = (
            "Development reproduction; exploratory PVC improvement; "
            "no independent clinical validation"
        )

        report["inputs_sha256"] = {
            str(path): sha for path, sha in hashes.items()
        }

        report["outputs_sha256"] = {
            path.name: v.digest(path)
            for path in work.iterdir()
            if path.is_file()
        }

        (work/"manifest.json").write_text(
            json.dumps(report, indent=2)+"\n"
        )

        require(not OUT.exists(), "Output already exists")

        work.rename(OUT)

    print("\nPASS | Independent fitted-tensor inference")
    print("PASS | Three trained PVC variability heads")
    print("PASS | All 92 statement outputs")
    print("PASS | Nine hierarchical stage pairs")
    print("PASS | Original artifacts unchanged")
    print("PASS | No retraining or held-out evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
