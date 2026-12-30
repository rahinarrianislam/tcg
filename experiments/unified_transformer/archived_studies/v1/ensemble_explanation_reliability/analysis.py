from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

OUT = Path(sys.argv[1])
R = Path.home() / "tcg-runs"

A = R / "u14a345.kYr4Jj"
AF = R / "u12c.BGbalJ"
ST = R / "u11c2r.2hi92b" / "replication"

SEED = 20270102
DRAWS = 5000
EPS = 1e-10

PAIRS = list(combinations(range(5), 2))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def similarity(t):
    require(t.ndim == 3, "Evidence dimensions")
    require(t.shape[0] == 5, "Five members required")

    norm = np.linalg.norm(t, axis=-1)
    valid = (norm > EPS).all(0)

    x = t[:, valid]
    v = x/norm[:, valid, None]

    top = np.argmax(np.abs(x), axis=2)

    cosine = np.mean([
        (v[i]*v[j]).sum(1)
        for i, j in PAIRS
    ], axis=0)

    top_agreement = np.mean([
        top[i] == top[j]
        for i, j in PAIRS
    ], axis=0)

    net = x.sum(2)
    magnitude = np.abs(net).sum(0)

    coherence = np.divide(
        np.abs(net.sum(0)),
        magnitude,
        out=np.full_like(magnitude, np.nan),
        where=magnitude > EPS,
    )

    sign_values = []

    for i, j in PAIRS:
        active = (
            (np.abs(net[i]) > EPS)
            & (np.abs(net[j]) > EPS)
        )

        sign_values.append(
            np.where(
                active,
                np.sign(net[i]) == np.sign(net[j]),
                np.nan,
            ).astype(float)
        )

    signs = np.stack(sign_values)
    count = np.isfinite(signs).sum(0)

    sign_agreement = np.divide(
        np.nansum(signs, axis=0),
        count,
        out=np.full(len(count), np.nan),
        where=count > 0,
    )

    consensus = np.mean(x, axis=0)

    component_coherence = (
        np.abs(consensus).sum(1)
        / np.abs(x).sum(2).mean(0)
    )

    values = {
        "cosine": cosine,
        "top_agreement": top_agreement,
        "sign_agreement": sign_agreement,
        "net_coherence": coherence,
        "component_coherence": component_coherence,
        "mean_abs_shift": np.abs(net).mean(0),
        "ensemble_logit_shift": net.mean(0),
    }

    return valid, values


def verify():
    x = np.ones((5, 10, 96), dtype=float)
    x[:, :, 0] = 2.
    x[:, 0] = 0.

    valid, values = similarity(x)

    require(valid.sum() == 9, "Zero-evidence exclusion")

    for key in [
        "cosine", "top_agreement",
        "sign_agreement", "net_coherence",
        "component_coherence",
    ]:
        np.testing.assert_allclose(
            values[key], 1., atol=1e-12
        )

    x[:2] *= -1

    valid, values = similarity(x)

    np.testing.assert_allclose(
        values["cosine"], -.2, atol=1e-12
    )

    np.testing.assert_allclose(
        values["net_coherence"], .2,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        values["sign_agreement"], .4,
        atol=1e-12,
    )

    print("PASS | Identical and opposing evidence")
    print("PASS | Zero-evidence handling")
    print("PASS | Ten member pairs")


verify()

manifest = json.loads((A / "manifest.json").read_text())

archive = A / "unified_uncertainty.npz"

require(
    digest(archive)
    == manifest["outputs"]["unified_uncertainty.npz"],
    "U14-A archive hash",
)

with np.load(archive, allow_pickle=False) as z:
    ids = z["ecg_id"]
    patients = z["patient_id"].reshape(-1)
    codes = z["codes"].astype(str)
    y = z["target"].astype(bool)
    logits = z["member_logits"].astype(float)
    pairs = z["member_pairs"]
    calibrated = z["calibrated"].astype(float)

require(logits.shape == (5, 2173, 35), "Logit shape")
require(len(np.unique(patients)) == 1881, "Patient count")
require(len(PAIRS) == 10, "Member comparisons")

print("PASS | Consolidated U14-A archive")
print("Member pairs:", pairs.tolist())


def bootstrap_patient(frame, seed):
    measurements = [
        "cosine", "top_agreement",
        "sign_agreement", "net_coherence",
        "component_coherence", "mean_abs_shift",
    ]

    patient = frame.groupby(
        "patient", sort=True
    )[measurements].mean()

    a = patient.to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    boot = np.empty((DRAWS, len(measurements)))

    for start in range(0, DRAWS, 50):
        n = min(50, DRAWS-start)

        idx = rng.integers(
            0, len(a), size=(n, len(a))
        )

        boot[start:start+n] = np.nanmean(
            a[idx], axis=1
        )

    result = []

    for j, name in enumerate(measurements):
        v = boot[:, j]
        v = v[np.isfinite(v)]

        result.append({
            "metric": name,
            "patients": int(np.isfinite(a[:, j]).sum()),
            "mean": np.nanmean(a[:, j]),
            "median": np.nanmedian(a[:, j]),
            "lower": np.quantile(v, .025) if len(v) else np.nan,
            "upper": np.quantile(v, .975) if len(v) else np.nan,
            "valid_draws": len(v),
        })

    return pd.DataFrame(result)


def analyze(code, root, pilot, seed):
    j = list(codes).index(code)

    inputs = {}
    terms = []
    frozen = []
    updated = []
    feature_names = None
    term_rows = []

    for i, (enc, fusion) in enumerate(pairs):
        enc = int(enc)
        folder = pilot if enc == 43 else root / f"member{enc}"
        path = folder / "predictions.npz"

        actual_hash = digest(path)
        inputs[str(path)] = actual_hash

        expected = manifest["inputs"].get(str(path))

        require(
            expected is not None and expected == actual_hash,
            f"Member hash: {path}",
        )

        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                ids, z["ecg_id"]
            )

            np.testing.assert_array_equal(
                patients, z["patient_id"].reshape(-1)
            )

            labels = z["codes"].astype(str).tolist()
            arms = z["arms"].astype(str).tolist()

            k = labels.index(code)
            f = arms.index("frozen")
            r = arms.index("real_tail")

            np.testing.assert_array_equal(
                y[:, j], z["target"][:, k]
            )

            ml = z["member_logits"].astype(float)
            term = z["terms"].astype(float)
            features = z["features"].astype(str)

            if feature_names is None:
                feature_names = features
            else:
                np.testing.assert_array_equal(
                    feature_names, features
                )

            q0 = ml[f, :, k]
            q1 = ml[r, :, k]

            np.testing.assert_allclose(
                logits[i, :, j], q1,
                atol=1e-6, rtol=1e-6,
            )

            require(term.ndim == 4, "Term dimensions")
            require(term.shape[1] == len(ids), "Term ECG count")
            require(np.isfinite(term).all(), "Nonfinite terms")

            delta = q1-q0

            errors = np.array([
                np.max(np.abs(
                    term[t, :, k].sum(1)-delta
                ))
                for t in range(term.shape[0])
            ])

            candidates = np.flatnonzero(errors < 2e-5)

            require(
                len(candidates) == 1,
                f"{code} member {enc} term errors {errors}",
            )

            row = int(candidates[0])
            selected = term[row, :, k]

            require(
                np.max(np.abs(selected.sum(1)-delta)) < 2e-5,
                "Additivity failure",
            )

            terms.append(selected)
            frozen.append(q0)
            updated.append(q1)

            term_rows.append({
                "code": code,
                "encoder": enc,
                "fusion": int(fusion),
                "term_row": row,
                "maximum_error": errors[row],
                "coordinates": selected.shape[1],
            })

    t = np.stack(terms)
    q0 = np.stack(frozen)
    q1 = np.stack(updated)

    expected_size = 96 if code == "AFIB" else 5
    require(t.shape == (5, 2173, expected_size),
            f"{code} evidence dimensions")

    valid, values = similarity(t)

    frame = pd.DataFrame(values)

    frame["patient"] = patients[valid]
    frame["ecg_id"] = ids[valid]
    frame["positive"] = y[valid, j]
    frame["calibrated"] = calibrated[valid, j]

    frame["probability_shift"] = (
        expit(q1).mean(0)-expit(q0).mean(0)
    )[valid]

    frame["code"] = code

    frame.to_csv(
        OUT / f"{code}_record_evidence.csv",
        index=False,
    )

    summaries = []

    for n, (label, subset) in enumerate([
        ("all", frame),
        ("positive", frame[frame.positive]),
        ("negative", frame[~frame.positive]),
    ]):
        require(len(subset) > 0, f"{code} empty stratum")

        summary = bootstrap_patient(subset, seed+n)
        summary["stratum"] = label
        summary["code"] = code
        summaries.append(summary)

    coordinates = []

    for i in range(5):
        x = t[i, y[:, j]]
        positive_patients = patients[y[:, j]]

        magnitude = pd.DataFrame(
            np.abs(x)
        ).groupby(positive_patients).mean().mean(0)

        signed = pd.DataFrame(
            x
        ).groupby(positive_patients).mean().mean(0)

        for k in range(t.shape[2]):
            coordinates.append({
                "code": code,
                "encoder": int(pairs[i, 0]),
                "coordinate": k,
                "mean_abs": magnitude.iloc[k],
                "mean_signed": signed.iloc[k],
            })

    coords = pd.DataFrame(coordinates)

    consensus = coords.groupby(
        "coordinate"
    )[["mean_abs", "mean_signed"]].mean()

    consensus = consensus.sort_values(
        "mean_abs", ascending=False
    )

    coords.to_csv(
        OUT / f"{code}_coordinates.csv",
        index=False,
    )

    np.savez_compressed(
        OUT / f"{code}_evidence.npz",
        ecg_id=ids,
        patient_id=patients,
        member_pairs=pairs,
        terms=t.astype(np.float32),
        frozen=q0,
        updated=q1,
        features=feature_names,
        valid=valid,
        target=y[:, j],
    )

    return {
        "code": code,
        "summary": pd.concat(summaries, ignore_index=True),
        "terms": pd.DataFrame(term_rows),
        "consensus": consensus,
        "features": feature_names.tolist(),
        "valid": int(valid.sum()),
        "inputs": inputs,
    }


print("\n=== PARALLEL EXPLANATION REPLAY ===")
print("U14-C1 | AFIB atrial evidence")
print("U14-C2 | STACH temporal evidence")

with ThreadPoolExecutor(max_workers=2) as executor:
    jobs = [
        executor.submit(
            analyze,
            "AFIB", AF,
            R / "u12ab.1MLts2" / "pilot",
            SEED,
        ),
        executor.submit(
            analyze,
            "STACH", ST,
            R / "u11c1.J1007V",
            SEED+10,
        ),
    ]

    results = [job.result() for job in jobs]

all_inputs = {str(archive): digest(archive)}

for result in results:
    print("\n===", result["code"], "===")

    print("Valid recording explanations:", result["valid"])
    print("Features:", result["features"])

    print("\n=== TERM RECONSTRUCTION ===")
    print(result["terms"].to_string(index=False))

    print("\n=== PATIENT-WEIGHTED AGREEMENT ===")

    print(
        result["summary"][[
            "stratum", "metric", "patients",
            "mean", "median", "lower", "upper"
        ]].round(6).to_string(index=False)
    )

    print("\n=== STRONGEST POSITIVE-CASE COORDINATES ===")

    print(
        result["consensus"].head(12)
        .round(6).to_string()
    )

    all_inputs.update(result["inputs"])

summary = pd.concat(
    [r["summary"] for r in results],
    ignore_index=True,
)

summary.to_csv(
    OUT / "explanation_reliability.csv",
    index=False,
)

pd.concat(
    [r["terms"] for r in results],
    ignore_index=True,
).to_csv(
    OUT / "term_reconstruction.csv",
    index=False,
)

for path, expected in all_inputs.items():
    require(digest(Path(path)) == expected, path)

record = {
    "status": "development_exploratory",
    "inputs": all_inputs,
    "seeds": [SEED, SEED+10],
    "draws": DRAWS,
    "member_pairs": pairs.tolist(),
    "scope": "AFIB and STACH residual branch evidence",
    "intervals": "pointwise percentile patient bootstrap",
    "limitations": [
        "development cohort",
        "coordinate identities require source verification",
        "residual branches only",
        "agreement does not establish physiological correctness",
        "zero-norm vectors excluded and counted",
    ],
    "outputs": {
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.suffix in (".csv", ".npz", ".py")
    },
}

(OUT / "manifest.json").write_text(
    json.dumps(record, indent=2)+"\n"
)

print("\nPASS | Ten member-pair comparisons")
print("PASS | Both updated physiological branches")
print("PASS | Archived additive evidence replay")
print("PASS | Patient-weighted explanation analysis")
print("PASS | Original artifacts unchanged")
print("PASS | No neural fitting or held-out evaluation")
print("DONE |", OUT)
