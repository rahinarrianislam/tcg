import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


def check(x, msg):
    if not x:
        raise ValueError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def cutoff(x, k):
    x = np.sort(
        np.asarray(x, dtype=np.float64)
    )[::-1]

    check(
        0 <= k <= len(x) and len(x) > 0,
        "Invalid threshold support",
    )

    return (
        -np.inf if k == len(x)
        else np.nextafter(x[k], np.inf)
    )


def rates(y, d):
    return np.stack([
        (d & y).sum(0) / y.sum(0),
        (~d & ~y).sum(0) / (~y).sum(0),
    ])


def matched(y, s, ge, fold):
    pred = np.zeros_like(y, dtype=bool)
    cuts = np.empty((5, y.shape[1]))

    for f in range(5):
        tr = fold != f
        te = ~tr

        for j in range(y.shape[1]):
            neg = tr & ~y[:, j]

            cuts[f, j] = cutoff(
                s[neg, j],
                int(ge[neg, j].sum()),
            )

            pred[te, j] = s[te, j] >= cuts[f, j]

    return pred, cuts


def intervals(y, ge, tcg, p):
    _, ix = np.unique(p, return_inverse=True)
    n = len(np.unique(p))
    k = y.shape[1]

    delta = tcg.astype(int) - ge.astype(int)

    rows = np.stack([
        y,
        ~y,
        y * delta,
        -(~y).astype(int) * delta,
    ], axis=1)

    totals = np.zeros((n, 4, k), dtype=np.float64)
    np.add.at(totals, ix, rows)

    def ratio(s):
        check(
            np.all(s[..., :2, :] > 0),
            "Empty resampled endpoint",
        )
        return s[..., 2:, :] / s[..., :2, :]

    point = ratio(totals.sum(0))
    rng = np.random.default_rng(20270103)
    draws = []

    # Simultaneous intervals for all 24 classwise contrasts.
    for _ in range(50):
        w = np.stack([
            np.bincount(
                rng.integers(n, size=n),
                minlength=n,
            )
            for _ in range(100)
        ])

        draws.append(
            ratio(
                (w @ totals.reshape(n, -1))
                .reshape(100, 4, k)
            )
        )

    draws = np.concatenate(draws)
    se = draws.std(0, ddof=1)

    zz = np.divide(
        draws - point,
        se,
        out=np.zeros_like(draws),
        where=se > 0,
    )

    q = np.quantile(
        np.max(np.abs(zz), axis=(1, 2)), .95
    )

    return point, point - q * se, point + q * se


def timing(t, ids, p):
    allids = t["ecg_id"]

    check(
        len(np.unique(allids)) == len(allids),
        "Duplicate timing recording",
    )

    index = {i: k for k, i in enumerate(allids)}
    ix = np.array([index[i] for i in ids])

    np.testing.assert_array_equal(
        t["patient_id"][ix], p
    )

    check(
        np.all(t["fold"][ix] == 8)
        and np.all(np.isin(t["fold"], np.arange(1, 9))),
        "Fold isolation",
    )

    offsets = t["offsets"]
    names = t["feature_names"].astype(str)

    check(
        len(offsets) == len(allids) + 1
        and offsets[0] == 0
        and np.all(np.diff(offsets) > 0),
        "Offsets",
    )

    x = t["physical"]
    obs = t["observed"].astype(bool)

    check(
        x.shape == obs.shape
        and x.shape == (offsets[-1], len(names)),
        "Timing shape",
    )

    col = np.flatnonzero(
        names == "previous_rr_s"
    ).item()

    fol = np.flatnonzero(
        names == "following_rr_s"
    ).item()

    features = np.full((len(ix), 6), np.nan)

    for r, i in enumerate(ix):
        a, b = map(int, offsets[i:i + 2])

        prev = x[a:b, col]
        valid = obs[a:b, col]

        nxt = x[a:b, fol]
        nv = obs[a:b, fol]

        check(
            not valid[0] and not nv[-1],
            "Boundary RR masks",
        )

        np.testing.assert_array_equal(
            valid[1:], nv[:-1]
        )

        np.testing.assert_allclose(
            prev[1:][valid[1:]],
            nxt[:-1][nv[:-1]],
            rtol=1e-6,
            atol=1e-7,
        )

        rr = prev[valid]

        check(
            np.isfinite(rr).all()
            and np.all(rr > 0),
            "Invalid observed RR",
        )

        features[r, 0] = b - a

        if len(rr):
            med = np.median(rr)

            features[r, 1:3] = med, 60 / med

            features[r, 5] = np.mean(
                rr < .8 * med
            )

        if len(rr) >= 2:
            features[r, 3] = np.std(rr) / np.mean(rr)

            pair = valid[1:] & valid[:-1]

            if pair.any():
                features[r, 4] = np.sqrt(
                    np.mean(
                        (
                            prev[1:][pair]
                            - prev[:-1][pair]
                        )**2
                    )
                )

    return features


def main():
    h5, b1, tf, out = map(Path, sys.argv[1:5])

    hn = h5 / "candidate_scores.npz"
    bn = b1 / "paired_predictions.npz"

    inputs = [
        hn,
        bn,
        tf,
        h5 / "candidate_manifest.json",
        b1 / "manifest.json",
    ]

    before = {str(p): sha(p) for p in inputs}

    check(
        json.loads(inputs[3].read_text())["prediction_sha256"]
        == before[str(hn)],
        "H5 hash",
    )

    check(
        json.loads(inputs[4].read_text())["output_sha256"]
        == before[str(bn)],
        "B1 hash",
    )

    check(
        before[str(tf)] ==
        "28a71ebe99db613d656093e357070296757acf084549f1d8ec4b0c3dafcfa5e1",
        "Timing hash",
    )

    h, b = load(hn), load(bn)

    for k in ("ecg_id", "patient_id"):
        np.testing.assert_array_equal(h[k], b[k])

    np.testing.assert_array_equal(
        h["arms"],
        ["original", "real", "permuted"],
    )

    codes = b["codes"].astype(str)

    cols = np.array([
        np.flatnonzero(
            h["codes"].astype(str) == c
        ).item()
        for c in codes
    ])

    y = b["target"].astype(bool)
    ge = b["ge_definite"].astype(bool)
    old = b["tcg_matched"].astype(bool)
    fold = b["fold"]

    check(
        y.shape == (2173, 12)
        and len(np.unique(b["patient_id"])) == 1881
        and set(fold) == set(range(5)),
        "B1 cohort",
    )

    np.testing.assert_array_equal(
        h["target"][:, cols], y
    )

    pred = h["candidate5_scores"][:, :, cols]
    members = expit(
        h["member_logits"]
    )[:, :, :, cols]

    np.testing.assert_allclose(
        members.mean(0),
        pred,
        rtol=1e-12,
        atol=1e-12,
    )

    np.testing.assert_array_equal(
        pred[1], b["raw_score"]
    )

    replay, cuts = matched(y, pred[1], ge, fold)

    np.testing.assert_array_equal(replay, old)
    np.testing.assert_array_equal(cuts, b["cuts"])

    print("PASS | Exact H5 ensemble and B1 operating-point replay")

    print("\n=== U11-B2 | DIAGNOSIS-SPECIFIC SCORE TAIL ===")

    point, lo, hi = intervals(
        y, ge, old, b["patient_id"]
    )

    arm_rates = np.stack([
        rates(y, matched(y, s, ge, fold)[0])
        for s in pred
    ])

    member_rates = np.stack([
        rates(y, matched(y, s, ge, fold)[0])
        for s in members[:, 1]
    ])

    print(
        "Code GE_sens TCG_sens delta CI_low CI_high "
        "GE_FP TCG_FP same_cohort_sens "
        "original_sens shuffled_sens member_min member_max"
    )

    with (out / "tail_audit.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)

        w.writerow([
            "code", "GE_sens", "TCG_sens",
            "delta", "lower", "upper",
            "specificity_delta", "spec_lower",
            "spec_upper", "GE_FP", "TCG_FP",
            "same_cohort_sensitivity",
            "original_sens", "permuted_sens",
            "member_min", "member_max",
            "GE_only_TP", "TCG_only_TP",
            "both_missed",
        ])

        for j, c in enumerate(codes):
            p = y[:, j]
            g = ge[:, j]
            t = old[:, j]
            s = pred[1, :, j]

            fp = int((g & ~p).sum())

            des = s >= cutoff(s[~p], fp)

            row = [
                c,
                rates(y, ge)[0, j],
                rates(y, old)[0, j],
                point[0, j],
                lo[0, j],
                hi[0, j],
                point[1, j],
                lo[1, j],
                hi[1, j],
                fp,
                int((t & ~p).sum()),
                des[p].mean(),
                arm_rates[0, 0, j],
                arm_rates[2, 0, j],
                member_rates[:, 0, j].min(),
                member_rates[:, 0, j].max(),
                int((p & g & ~t).sum()),
                int((p & t & ~g).sum()),
                int((p & ~g & ~t).sum()),
            ]

            w.writerow(row)

            print(
                c,
                *np.round(row[1:6], 4),
                *row[9:11],
                *np.round(row[11:16], 4),
            )

    print("\n=== COMMON HIGH-SPECIFICITY DISCRIMINATION ===")

    with (out / "partial_roc.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)

        w.writerow([
            "code", "arm", "AUROC", "AP",
            "standardized_pAUC_FPR_0.02",
            "standardized_pAUC_FPR_0.01",
        ])

        for a, name in enumerate(h["arms"]):
            values = []

            for j, c in enumerate(codes):
                p = y[:, j]
                s = pred[a, :, j]

                v = [
                    roc_auc_score(p, s),
                    average_precision_score(p, s),
                    roc_auc_score(p, s, max_fpr=.02),
                    roc_auc_score(p, s, max_fpr=.01),
                ]

                w.writerow([c, name, *v])
                values.append(v)

            print(
                name, *np.round(np.mean(values, 0), 5)
            )

    print("\n=== U11-B3 | PHYSICAL TIMING EVIDENCE ===")

    features = timing(
        load(tf),
        b["ecg_id"],
        b["patient_id"],
    )

    names = [
        "beats",
        "median_RR_s",
        "rate_bpm",
        "RR_CV",
        "RR_RMSSD_s",
        "short_RR_fraction",
    ]

    with (out / "timing_disagreement.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)

        w.writerow([
            "code", "group", "recordings", "patients",
            "feature", "available", "median", "p25", "p75",
        ])

        for c in ("AFIB", "STACH", "SBRAD", "PAC"):
            j = np.flatnonzero(codes == c).item()

            p = y[:, j]
            g = ge[:, j]
            t = old[:, j]

            groups = (
                ("both_correct", p & g & t),
                ("GE_only", p & g & ~t),
                ("TCG_only", p & ~g & t),
                ("both_missed", p & ~g & ~t),
            )

            for name, sel in groups:
                vals = []

                for k, feature in enumerate(names):
                    v = features[sel, k]
                    v = v[np.isfinite(v)]

                    q = (
                        np.quantile(v, [.5, .25, .75])
                        if len(v)
                        else [np.nan] * 3
                    )

                    w.writerow([
                        c,
                        name,
                        int(sel.sum()),
                        len(np.unique(b["patient_id"][sel])),
                        feature,
                        len(v),
                        *q,
                    ])

                    vals.append(q[0])

                print(
                    c, name,
                    "n", sel.sum(),
                    "rate/CV/RMSSD",
                    *np.round(np.array(vals)[2:5], 4),
                )

    print("\n=== SINGLE OBSERVABLE TIMING RANKING CONTROLS ===")

    for c, k, sign in (
        ("STACH", 2, 1),
        ("SBRAD", 2, -1),
        ("AFIB", 3, 1),
        ("PAC", 5, 1),
    ):
        j = np.flatnonzero(codes == c).item()

        ok = np.isfinite(features[:, k])
        p = y[ok, j]

        print(
            c, names[k],
            "available", ok.sum(),
            "observable_AUC",
            round(
                roc_auc_score(
                    p, sign * features[ok, k]
                ), 5
            ),
            "TCG_AUC_same_cohort",
            round(
                roc_auc_score(
                    p, pred[1, ok, j]
                ), 5
            ),
        )

    check(
        before == {k: sha(k) for k in before},
        "Source modified",
    )

    (out / "manifest.json").write_text(
        json.dumps({
            "inputs": before,
            "status": "development_exploratory",
            "bootstrap": (
                "fixed predictions; simultaneous 24 contrasts"
            ),
            "no_new_training": True,
        }, indent=2) + "\n"
    )

    print("PASS | 24 patient-clustered simultaneous intervals")
    print("PASS | Timing alignment and physical RR consistency")
    print("PASS | Original inputs unchanged; no new model fitting")
    print("DONE |", out)


if __name__ == "__main__":
    main()
