import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit

ARMS = ("original", "real", "permuted")
METHODS = ("raw", "offset", "adaptive")
RATES = (.10, .02)
EPS = 1e-9


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def predict(z, ab):
    return expit(ab[0] + ab[1] * z)


def counts(y, p):
    return (
        len(np.unique(p[y == 1])),
        len(np.unique(p[y == 0])),
    )


def fit(z, y, patient):
    pos, neg = counts(y, patient)

    # Preserve predictions when calibration support is inadequate.
    if min(pos, neg) < 5:
        return (
            np.array([[0., 1.], [0., 1.]]),
            ("insufficient", "insufficient"),
        )

    a = brentq(
        lambda a: (expit(z + a) - y).sum() + a / 25.,
        -30., 30.,
    )
    offset = np.array([a, 1.])

    if min(pos, neg) < 20:
        return (
            np.stack([offset, offset]),
            ("offset", "offset_fallback"),
        )

    # Fixed regularization with no development-set tuning.
    def obj(ab):
        a, b = ab
        q = a + b * z
        e = expit(q) - y

        return (
            (np.logaddexp(0, q) - y * q).sum()
            + a * a / 50
            + (b - 1)**2 / 2,
            np.array([
                e.sum() + a / 25.,
                np.dot(e, z) + b - 1,
            ]),
        )

    bounds = np.array([[-30., 30.], [.05, 10.]])

    result = minimize(
        obj, offset, jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "ftol": 1e-12,
            "gtol": 1e-8,
            "maxiter": 500,
        },
    )

    ab = result.x
    grad = obj(ab)[1]

    projected = ab - np.clip(
        ab - grad, bounds[:, 0], bounds[:, 1]
    )

    require(
        np.isfinite(ab).all()
        and np.max(np.abs(projected)) / len(z) < 1e-6,
        f"Calibration optimization failed: {result.message}",
    )
    require(ab[1] > 0, "Nonmonotone calibrator")

    return np.stack([offset, ab]), ("offset", "affine")


def threshold(p, y, rate):
    # Conservative empirical cutoff, including tied predictions.
    neg = np.sort(p[y == 0])[::-1]
    require(len(neg) > 0, "No negative calibration recordings")

    allowed = int(np.floor(rate * len(neg) + 1e-12))
    t = np.nextafter(neg[allowed], np.inf)

    require(
        np.sum(neg >= t) <= allowed,
        "Specificity threshold violation",
    )
    return t


def crossfit(probs, y, p, keep):
    n, k = y.shape
    unique, inverse = np.unique(p, return_inverse=True)

    rng = np.random.default_rng(20261231)
    mapping = np.empty(len(unique), dtype=int)
    mapping[rng.permutation(len(unique))] = (
        np.arange(len(unique)) % 5
    )
    fold = mapping[inverse]

    z = logit(np.clip(probs, EPS, 1 - EPS))

    scores = np.empty((len(ARMS), len(METHODS), n, k))
    scores[:, 0] = probs

    status = np.empty((len(ARMS), 2, 5, k), dtype="U24")
    params = np.empty((len(ARMS), 2, 5, k, 2))

    decisions = np.zeros(
        (len(ARMS), len(METHODS), len(RATES), n, len(keep)),
        dtype=bool,
    )
    cv_thresholds = np.empty(
        (len(ARMS), len(METHODS), len(RATES), 5, len(keep))
    )

    for f in range(5):
        tr = fold != f
        te = ~tr

        require(
            set(p[tr]).isdisjoint(p[te]),
            "Patient overlap",
        )

        for a in range(len(ARMS)):
            for j in range(k):
                ab, st = fit(z[a, tr, j], y[tr, j], p[tr])
                params[a, :, f, j] = ab
                status[a, :, f, j] = st

                for m in (1, 2):
                    scores[a, m, te, j] = predict(
                        z[a, te, j], ab[m - 1]
                    )

            for l, j in enumerate(keep):
                for m in range(len(METHODS)):
                    train = (
                        probs[a, tr, j] if m == 0
                        else predict(
                            z[a, tr, j], params[a, m - 1, f, j]
                        )
                    )

                    for t, rate in enumerate(RATES):
                        cut = threshold(train, y[tr, j], rate)
                        cv_thresholds[a, m, t, f, l] = cut
                        decisions[a, m, t, te, l] = (
                            scores[a, m, te, j] >= cut
                        )

        print(
            "Cross-fit group", f + 1, "/5",
            int(te.sum()), "recordings",
            flush=True,
        )

    require(np.isfinite(scores).all(), "Nonfinite held-out scores")

    return fold, scores, status, params, decisions, cv_thresholds


def proper(scores, y):
    p = np.clip(scores, EPS, 1 - EPS)

    return np.stack([
        (scores - y)**2,
        -y * np.log(p) - (1 - y) * np.log1p(-p),
    ], axis=-1)


def bootstrap(scores, y, patient, keep, out):
    losses = proper(scores[..., keep], y[:, keep]).mean(axis=-2)

    comparisons = [
        ("real_offset-raw", (1, 1), (1, 0)),
        ("real_adaptive-raw", (1, 2), (1, 0)),
        ("real_adaptive-offset", (1, 2), (1, 1)),
        ("adaptive_real-original", (1, 2), (0, 2)),
        ("adaptive_real-permuted", (1, 2), (2, 2)),
    ]

    differences = np.stack([
        losses[a] - losses[b]
        for _, a, b in comparisons
    ], axis=1)

    _, inverse = np.unique(patient, return_inverse=True)
    n = int(inverse.max()) + 1
    size = np.bincount(inverse)

    sums = np.zeros((n, len(comparisons), 2))
    np.add.at(sums, inverse, differences)

    observed = differences.mean(0)
    rng = np.random.default_rng(20270101)
    draws = []

    # Patient-clustered paired resampling.
    for start in range(0, 5000, 100):
        w = np.stack([
            np.bincount(
                rng.integers(n, size=n), minlength=n
            )
            for _ in range(100)
        ])

        draws.append(
            ((w @ sums.reshape(n, -1)) / (w @ size)[:, None])
            .reshape(100, -1, 2)
        )

    draws = np.concatenate(draws)
    se = draws.std(0, ddof=1)

    standardized = np.divide(
        draws - observed, se,
        out=np.zeros_like(draws),
        where=se > 0,
    )

    critical = np.quantile(
        np.max(np.abs(standardized), axis=(1, 2)), .95
    )

    lo = observed - critical * se
    hi = observed + critical * se

    print("\n=== PAIRED CALIBRATION CONTRASTS | LOWER IS BETTER ===")

    for j, (name, _, _) in enumerate(comparisons):
        for m, metric in enumerate(("Brier", "NLL")):
            print(
                name, metric,
                *np.round([observed[j, m], lo[j, m], hi[j, m]], 7)
            )

    np.savez_compressed(
        out / "bootstrap.npz",
        contrasts=[c[0] for c in comparisons],
        metrics=["Brier", "NLL"],
        draws=draws, delta=observed, lower=lo, upper=hi,
    )


def tests():
    rng = np.random.default_rng(421)
    z = np.linspace(-4, 4, 1000)
    y = rng.binomial(1, expit(.8 + .7 * z))

    ab, st = fit(z, y, np.arange(len(z)))

    require(
        st[1] == "affine"
        and np.all(np.diff(predict(z, ab[1])) > 0),
        "Monotonicity test",
    )

    require(
        proper(predict(z, ab[1]), y)[:, 1].mean()
        < proper(expit(z), y)[:, 1].mean(),
        "Synthetic calibration test",
    )

    for n in (1, 6, 30):
        v = np.zeros(100, dtype=int)
        v[:n] = 1

        _, st = fit(z[:100], v, np.arange(100))

        require(
            st[1] == {
                1: "insufficient",
                6: "offset_fallback",
                30: "affine",
            }[n],
            "Support rule",
        )

    x = np.array([.9, .9, .8, .4, .3, .2])

    require(
        np.sum(x >= threshold(x, np.zeros(6), .2)) <= 1,
        "Threshold ties",
    )

    print(
        "PASS | Monotonicity, proper-score, support "
        "and tied-threshold tests"
    )


def main():
    source, out = map(Path, sys.argv[1:3])

    manifest_path = source / "candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    file = source / "candidate_scores.npz"

    require(
        sha(file) == manifest["prediction_sha256"],
        "Candidate score hash mismatch",
    )
    require(
        manifest["status"] == "development_candidate",
        "Unexpected candidate status",
    )

    checked = {
        str(file): sha(file),
        str(manifest_path): sha(manifest_path),
    }

    for member in manifest["members"]:
        for key in ("base", "observable"):
            p = member[key]
            checked[p] = sha(p)
            require(
                checked[p] == member[key + "_sha256"],
                "Checkpoint hash mismatch",
            )

    with np.load(file, allow_pickle=False) as w:
        z = {k: w[k] for k in w.files}

    np.testing.assert_array_equal(z["arms"], ARMS)
    np.testing.assert_array_equal(
        z["encoder_fusion_seeds"],
        [[42, 43], [43, 43], [44, 44], [45, 45], [46, 46]],
    )

    probs = z["candidate5_scores"]
    y = z["target"]
    p = z["patient_id"]
    codes = z["codes"].astype(str)
    keep = z["keep"]

    if keep.shape == (71,) and np.isin(keep, [0, 1]).all():
        keep = np.flatnonzero(keep)

    require(
        probs.shape == (3, 2173, 71)
        and y.shape == (2173, 71),
        "Unexpected cohort",
    )
    require(
        len(np.unique(z["ecg_id"])) == 2173
        and len(np.unique(p)) == 1881,
        "Cohort IDs",
    )
    require(
        len(keep) == 35
        and len(np.unique(keep)) == 35
        and y.shape[1] == len(codes),
        "Endpoint alignment",
    )
    require(
        np.isin(y, [0, 1]).all()
        and np.isfinite(probs).all()
        and np.all((probs >= 0) & (probs <= 1)),
        "Invalid scores",
    )

    np.testing.assert_allclose(
        probs,
        expit(z["member_logits"]).mean(0),
        atol=1e-12, rtol=1e-12,
    )

    print("PASS | Five-encoder model and frozen development score replay")

    fold, scores, st, params, decisions, cv_thresholds = crossfit(
        probs, y, p, keep
    )
    losses = proper(scores, y)

    print("\n=== U11-A1 | PATIENT-CROSSFITTED CALIBRATION ===")

    for a, arm in enumerate(ARMS):
        for m, method in enumerate(METHODS):
            print(
                arm, method,
                "35 Brier/NLL", losses[a, m, :, keep, :].mean(axis=(0, 1)),
                "71 Brier/NLL", losses[a, m].mean(axis=(0, 1)),
            )

    print("\n=== REAL ADAPTIVE | FIT SUPPORT ===")
    vals, cnt = np.unique(st[1, 1], return_counts=True)
    print(dict(zip(vals, cnt)))

    np.savez_compressed(
        out / "crossfit.npz",
        ecg_id=z["ecg_id"], patient_id=p, codes=codes,
        target=y, keep=keep, arms=ARMS, methods=METHODS,
        fold=fold, scores=scores, fit_status=st, params=params,
        decisions=decisions, cv_thresholds=cv_thresholds,
        rates=RATES,
    )

    with (out / "class_calibration.csv").open("w", newline="") as f:
        w = csv.writer(f)

        w.writerow([
            "arm", "method", "code", "supported",
            "positive_patients", "negative_patients",
            "prevalence", "mean_score", "Brier", "NLL",
        ])

        for a, arm in enumerate(ARMS):
            for m, method in enumerate(METHODS):
                for j, code in enumerate(codes):
                    w.writerow([
                        arm, method, code, j in keep,
                        *counts(y[:, j], p),
                        y[:, j].mean(),
                        scores[a, m, :, j].mean(),
                        *losses[a, m, :, j].mean(0),
                    ])

    print("\n=== U11-A2 | CROSS-FITTED OPERATING-POINT SCREEN ===")

    with (out / "operating_points.csv").open("w", newline="") as f:
        w = csv.writer(f)

        w.writerow([
            "arm", "method", "target_specificity", "code",
            "TP", "FN", "FP", "TN",
            "sensitivity", "specificity", "PPV",
        ])

        for a, arm in enumerate(ARMS):
            for m, method in enumerate(METHODS):
                for t, rate in enumerate(RATES):
                    truth = y[:, keep].astype(bool)
                    d = decisions[a, m, t]

                    tp = (d & truth).sum(0)
                    fn = (~d & truth).sum(0)
                    fp = (d & ~truth).sum(0)
                    tn = (~d & ~truth).sum(0)

                    sens = tp / (tp + fn)
                    spec = tn / (tn + fp)

                    ppv = np.divide(
                        tp, tp + fp,
                        out=np.full(len(keep), np.nan),
                        where=(tp + fp) > 0,
                    )

                    for j, k in enumerate(keep):
                        w.writerow([
                            arm, method, 1 - rate, codes[k],
                            tp[j], fn[j], fp[j], tn[j],
                            sens[j], spec[j], ppv[j],
                        ])

                    if a == 1:
                        print(
                            method, "target", 1 - rate,
                            "mean sensitivity", sens.mean(),
                            "mean specificity", spec.mean(),
                        )

    bootstrap(scores, y, p, keep, out)

    # Fit candidate calibrators for subsequent frozen validation.
    latent = logit(np.clip(probs, EPS, 1 - EPS))
    full = np.empty((3, 2, 71, 2))
    full_status = np.empty((3, 2, 71), dtype="U24")
    cuts = np.empty((3, 3, 2, len(keep)))

    for a in range(3):
        for j in range(71):
            full[a, :, j], full_status[a, :, j] = fit(
                latent[a, :, j], y[:, j], p
            )

        for j, k in enumerate(keep):
            for m in range(3):
                scores_fit = (
                    probs[a, :, k] if m == 0
                    else predict(latent[a, :, k], full[a, m - 1, k])
                )

                for t, rate in enumerate(RATES):
                    cuts[a, m, t, j] = threshold(
                        scores_fit, y[:, k], rate
                    )

    np.savez_compressed(
        out / "full_development_calibrators.npz",
        arms=ARMS, methods=METHODS[1:], codes=codes,
        params=full, fit_status=full_status, keep=keep,
        threshold_methods=METHODS, rates=RATES,
        thresholds=cuts, clip=EPS,
    )

    require(
        checked == {p: sha(p) for p in checked},
        "Frozen input changed",
    )

    (out / "manifest.json").write_text(json.dumps({
        "status": "development_calibration_candidates",
        "source": str(source),
        "inputs": checked,
        "validation": "five-fold patient-group crossfit",
        "bootstrap": "fixed out-of-fold predictions, patient clusters, 5000 draws",
        "calibrator_sha256": sha(
            out / "full_development_calibrators.npz"
        ),
        "clinical_use": False,
    }, indent=2) + "\n")

    print("PASS | All 71 statements retained; rare-support fallbacks recorded")
    print("PASS | No new neural model fitting or fold-9/10 access")
    print("DONE |", out)


if __name__ == "__main__":
    tests()
    if len(sys.argv) > 1:
        main()
