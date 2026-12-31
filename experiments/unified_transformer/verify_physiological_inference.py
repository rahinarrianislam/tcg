"""Package and verify the integrated physiological Transformer."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from experiments.unified_transformer import physiological_inference as model


ROOT = Path(__file__).resolve().parents[2]

REGISTRY = ROOT / (
    "results/u8d_inventory_v1/"
    "20261229_010507_230280/registry.csv"
)

TIMING = ROOT / (
    "results/u9b_timing_v1/"
    "20261229_011822_773824/timing_features.npz"
)

MORPHOLOGY = ROOT / (
    "results/ac15_hierarchical_v1/"
    "514dfbf2741ce8cd41a8/beat_features.npz"
)

OUTPUT = ROOT / "results/physiological_transformer/v1"

SEEDS = model.SEEDS
require = model.require


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def align(source, wanted):
    index = pd.Index(source)

    require(index.is_unique, "Duplicate source IDs")
    require(pd.Index(wanted).is_unique, "Duplicate requested IDs")

    order = index.get_indexer(wanted)

    require((order >= 0).all(), "Missing ECG identity")

    return order


def compare(label, actual, expected, tolerance):
    actual = np.asarray(actual)
    expected = np.asarray(expected)

    require(
        actual.shape == expected.shape,
        f"{label}: {actual.shape} versus {expected.shape}",
    )

    require(
        np.isfinite(actual).all()
        and np.isfinite(expected).all(),
        f"Nonfinite {label}",
    )

    error = np.abs(actual.astype(float) - expected)

    if error.max() > tolerance:
        loc = np.unravel_index(error.argmax(), error.shape)

        raise ValueError(
            f"{label} max error {error.max():.9g} "
            f"at {loc}, tolerance {tolerance}"
        )

    return float(error.max())


def normalization(path, shape):
    with np.load(path, allow_pickle=False) as z:
        center = z["center"]
        scale = z["scale"]

    require(
        center.shape == scale.shape
        and np.broadcast_shapes(center.shape, shape) == shape
        and np.isfinite(center).all()
        and np.isfinite(scale).all()
        and (scale > 0).all(),
        f"Invalid normalization: {path}",
    )

    return (
        torch.from_numpy(center.copy()),
        torch.from_numpy(scale.copy()),
    )


def export(runs, sources):
    def source(path):
        sources[path] = digest(path)
        return path

    qrs = source(runs / "r2c3e2-f.T9LFC1/normalized.npz")
    beats = source(runs / "r2c3e1.CxSDbG/qrs.npz")

    require(
        sources[beats] ==
        "fce87c17565468f31feeabcb854a804979414f4bc644fbdc4b2091beeefca972",
        "QRS archive provenance",
    )

    source(TIMING)

    require(
        sources[TIMING] ==
        "28a71ebe99db613d656093e357070296757acf084549f1d8ec4b0c3dafcfa5e1",
        "Timing archive provenance",
    )

    with np.load(beats, allow_pickle=False) as z:
        precision = z["values_mV"].dtype.name

        np.testing.assert_array_equal(
            z["features"].astype(str),
            ["QRS_span_mV", "QRS_rms_mV"],
        )

        np.testing.assert_array_equal(
            np.char.upper(z["leads"].astype(str)),
            np.char.upper(model.atrial.LEADS),
        )

    with np.load(qrs, allow_pickle=False) as z:
        median_precision = z["median_mV"].dtype.name

    stats = {
        "morph": normalization(source(MORPHOLOGY), (12, 40)),
        "time": normalization(TIMING, (6,)),
        "qrs": normalization(qrs, (12, 2)),
        "qrs_precision": precision,
        "median_precision": median_precision,
    }

    members = {}
    codes = None

    for seed in SEEDS:
        checkpoint = source(
            runs / "integrated_transformer_v1"
            / f"seed{seed}.pt"
        )

        state = model.load_checkpoint(checkpoint)

        names = list(map(str, state["codes"]))

        if codes is None:
            codes = names

        require(
            int(state["seed"]) == seed
            and names == codes
            and list(state["native_codes"]) == codes[:71],
            f"Vocabulary seed {seed}",
        )

        member = {
            k: state[k]
            for k in (
                "encoder", "fusion",
                "staging", "staging_clip",
            )
        }

        folder = runs / (
            "r2c3h34.QNcXZ6"
            if seed == 44
            else "r2c3h5.bHWvfx"
        )

        member["qrs"] = model.load_checkpoint(
            source(folder / f"H4_{seed}_real.pt")
        )

        qref = source(
            folder / f"H4_{seed}_predictions.npz"
        )

        with np.load(qref, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["codes"].astype(str), codes[:71]
            )

        member["norm"] = {}
        member["local"] = {}

        for code, key, sub, expected, shape in (
            (
                "AFIB", "af", "u12c.BGbalJ",
                model.atrial.FEATURES, (12, 8),
            ),
            (
                "STACH", "st", "u11c2r.2hi92b/replication",
                model.temporal.FEATURES, (5,),
            ),
        ):
            folder = runs / sub / f"member{seed}"

            member[key] = model.load_checkpoint(
                source(folder / "real_tail.pt")
            )

            archive = source(folder / "predictions.npz")

            with np.load(archive, allow_pickle=False) as z:
                local = z["codes"].astype(str).tolist()

                np.testing.assert_array_equal(
                    z["features"].astype(str), expected
                )

            require(
                len(local) == len(set(local)) == 4
                and code in local
                and set(local) <= set(codes[:71]),
                f"Local vocabulary {code}",
            )

            member["local"][code] = local
            member["norm"][code] = normalization(archive, shape)

        members[seed] = member

        print("PASS | Seed", seed, "parameter assembly")

    return {
        "format": "tcg-u19-v1",
        "codes": codes,
        "seeds": list(SEEDS),
        "stats": stats,
        "members": members,
    }


def references(runs, sources, ids, patients, codes):
    def load(folder, filename, columns):
        path = runs / folder / filename
        sources[path] = digest(path)

        z = read(path)
        order = align(z["ecg_id"], ids)

        np.testing.assert_array_equal(
            z["patient_id"][order], patients
        )

        np.testing.assert_array_equal(
            z["codes"].astype(str), codes[:columns]
        )

        if "seeds" in z:
            np.testing.assert_array_equal(z["seeds"], SEEDS)

        return z, order

    original, i = load(
        "integrated_inference_v1",
        "predictions.npz",
        92,
    )

    corrections, j = load(
        "physiological_reproduction_v1",
        "corrections.npz",
        71,
    )

    enhanced, k = load(
        "physiological_integration_reference_v1",
        "predictions.npz",
        92,
    )

    print("C5 archive keys:", list(enhanced))

    np.testing.assert_array_equal(
        original["target"][i],
        enhanced["target"][k],
    )

    base = original["native_member_logits"][:, i]
    delta = corrections["corrections"][:, j]
    stage = original["member_conditional_acute"][:, i]

    native = expit(base.astype(float) + delta)

    children = []

    for m, name in enumerate(codes[71:]):
        parent, suffix = name.rsplit("_", 1)
        q = stage[:, :, m]

        children.append(
            native[:, :, codes.index(parent)]
            * (q if suffix == "AC" else 1-q)
        )

    member = np.concatenate(
        [native, np.stack(children, axis=-1)],
        axis=-1,
    )

    if "member_probabilities" in enhanced:
        compare(
            "C5 member reference",
            member,
            enhanced["member_probabilities"][:, k],
            2e-6,
        )

    candidates = [
        key for key in (
            "enhanced",
            "enhanced_probabilities",
            "probabilities_enhanced",
            "probabilities",
        )
        if key in enhanced
        and enhanced[key].shape == (len(ids), 92)
    ]

    require(
        bool(candidates),
        f"Missing C5 ensemble scores: {list(enhanced)}",
    )

    ensemble = enhanced[candidates[0]][k]

    compare(
        "C5 ensemble reference",
        member.mean(0),
        ensemble,
        2e-6,
    )

    return {
        "native_logits": base,
        "corrections": delta,
        "acute": stage,
        "members": member,
        "enhanced": ensemble,
    }


def replay(runs, ensemble, sources):
    sources[REGISTRY] = digest(REGISTRY)

    frame = pd.read_csv(REGISTRY)

    require(
        pd.api.types.is_bool_dtype(frame.available),
        "Invalid registry availability",
    )

    frame = frame.loc[
        frame.available & frame.strat_fold.eq(8)
    ].sort_values("ecg_id")

    ids = frame.ecg_id.to_numpy()
    patients = frame.patient_id.to_numpy()

    require(
        len(ids) == len(set(ids)) == 2173
        and len(set(patients)) == 1881,
        "Development cohort",
    )

    timing = read(TIMING)

    np.testing.assert_array_equal(
        timing["feature_names"],
        model.timing.NAMES,
    )

    pos = align(timing["ecg_id"], ids)

    np.testing.assert_array_equal(
        timing["patient_id"][pos], patients
    )

    require(
        np.all(timing["fold"][pos] == 8)
        and set(timing["fold"]) == set(range(1, 9)),
        "Development isolation",
    )

    require(
        set(patients).isdisjoint(
            timing["patient_id"][timing["fold"] < 8]
        ),
        "Patient crossover",
    )

    ref = references(
        runs, sources, ids, patients, ensemble.codes
    )

    print("PASS | U18, U19-C4 and U19-C5 alignment")

    tolerances = {
        "native_logits": 2e-5,
        "corrections": 2e-5,
        "acute": 2e-6,
        "members": 5e-6,
        "enhanced": 5e-6,
    }

    maxima = dict.fromkeys(tolerances, 0.)

    for start in range(0, len(ids), 24):
        part = frame.iloc[start:start+24]

        records = []

        for row, ix in zip(
            part.itertuples(), pos[start:start+24]
        ):
            path = ROOT / Path(row.archive).expanduser()

            require(
                digest(path) == row.sha256,
                f"Source tensor hash mismatch at index {ix}",
            )

            a, b = timing["offsets"][ix:ix+2]

            require(b-a == row.beats, "Beat count mismatch")

            records.append(
                model.read_record(
                    path,
                    row.ecg_id,
                    timing["qrs_samples"][a:b],
                )
            )

        result = ensemble(records)
        end = start + len(records)

        for key, tolerance in tolerances.items():
            expected = (
                ref[key][start:end]
                if key == "enhanced"
                else ref[key][:, start:end]
            )

            error = compare(
                f"{key} starting at {start}",
                result[key],
                expected,
                tolerance,
            )

            maxima[key] = max(maxima[key], error)

        if start == 0 or end % 480 == 0 or end == len(ids):
            print(
                f"Verified {end}/{len(ids)} ECGs",
                flush=True,
            )

    return {
        "ecgs": len(ids),
        "patients": len(set(patients)),
        "seeds": list(SEEDS),
        "member_scores": len(ids)*92*3,
        "max_absolute_error": maxima,
        "tolerances": tolerances,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--runs",
        type=Path,
        default=Path.home() / "tcg-runs",
    )

    args = parser.parse_args()
    runs = args.runs.expanduser().resolve()

    torch.set_num_threads(2)

    require(
        not OUTPUT.exists(),
        f"Existing result preserved: {OUTPUT}",
    )

    git = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()

    print("=== U19-E | FULL PHYSIOLOGICAL INFERENCE ===")
    print("Git revision:", git)

    sources = {}

    for module in (
        model,
        model.ac,
        model.ac.geo,
        model.fusion,
        model.fusion.a,
        model.timing,
        model.temporal,
        model.atrial,
    ):
        path = Path(module.__file__).resolve()
        sources[path] = digest(path)

    sources[Path(__file__).resolve()] = digest(__file__)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=OUTPUT.parent
    ) as temporary:
        work = Path(temporary) / "v1"
        work.mkdir()

        path = work / "model.pt"

        torch.save(export(runs, sources), path)

        ensemble = model.PhysiologicalEnsemble.from_checkpoint(
            path
        )

        print("PASS | Three strict integrated model loads")

        report = replay(runs, ensemble, sources)

        require(
            all(digest(p) == h for p, h in sources.items()),
            "Source changed during verification",
        )

        report.update(
            git=git,
            source_sha256={
                str(k): v for k, v in sources.items()
            },
            model_sha256=digest(path),
            torch=str(torch.__version__),
            numpy=np.__version__,
        )

        (work / "verification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

        require(not OUTPUT.exists(), "Output already exists")
        work.rename(OUTPUT)

    print("\n=== NUMERICAL EQUIVALENCE ===")

    for key, error in report["max_absolute_error"].items():
        print(key, f"{error:.9g}")

    print("PASS |", report["member_scores"], "member scores")
    print("PASS | All 92 statement outputs")
    print("PASS | Nine complementary stage pairs")
    print("PASS | Independent fitted-tensor inference")
    print("PASS | Original artifacts unchanged")
    print("PASS | No training or held-out evaluation")
    print("DONE |", OUTPUT)


if __name__ == "__main__":
    main()
