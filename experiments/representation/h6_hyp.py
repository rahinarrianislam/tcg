"""H6. Patient-separated HYP readout on the frozen TCG pipeline.

Fit morphology heads on folds 1-7, blend with the five-seed
base and set one global cutoff per arm and view on fold 8.
Evaluate once on fold 9, which has been used previously.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)
from threadpoolctl import threadpool_limits

from reproducibility.provenance import run


R = Path("results")

DEV = R / (
    "g4f_diagnostic_screen_v1/"
    "20261227_171409_710097/features/cohort.npz"
)

CACHE = R / (
    "ac15_hierarchical_v1/"
    "514dfbf2741ce8cd41a8/beat_features.npz"
)

SSL = R / (
    "ssl_morphology_v1/"
    "d87089eb724fc6f9569a/C_ssl_ensemble.npz"
)

ROOT = R / "h6_hyp_v1"

ORIGINAL = R / (
    "ua3_regional_residual_v1/"
    "20261227_174510_957606/original_40.npy"
)

SCREEN = R / (
    "u3_cross_lead_distillation_v1/"
    "20261227_180344_889596/fold8_predictions.npz"
)

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")

VIEWS = {
    "all12": tuple(range(12)),
    "I": (0,),
    "II": (1,),
}

CONFIGS = (
    "all12", "I", "II",
    "II_V1_V5", "limb6", "chest6",
)

ARMS = ("base", "pooled", "conditional")

H, S = 1, 4
SEED = 271229
DRAWS = 10000
BEATS = 217001


def check(condition, message):
    if not condition:
        raise ValueError(message)


def groups(y, e):
    """Define eligible HYP and STTC subgroups."""
    h = y[:, H] == 1
    joint = e[:, H] & e[:, S]

    return dict(
        overall=e[:, H],
        absent=joint & (y[:, S] == 0),
        present=joint & (y[:, S] == 1),
        isolated=e.all(1) & h & (y.sum(1) == 1),
    )


def cutoff(negative):
    """Respect the 2% false-positive budget including ties."""
    s = np.sort(
        np.asarray(negative, dtype=float)
    )[::-1]

    check(
        len(s) and np.isfinite(s).all(),
        "Invalid negative scores",
    )

    return np.nextafter(
        s[len(s) // 50],
        np.inf,
    )


def summary(x):
    """Aggregate early-wave morphology across individual beats."""
    z = np.concatenate(
        (x[..., :24], x[..., 34:37]),
        axis=-1,
    )

    m = np.median(z, axis=0)
    mad = np.median(abs(z - m), axis=0)

    return np.concatenate(
        [m, mad, np.minimum(m*m, 25.)],
        axis=-1,
    )


def features(ids, path):
    """Stream normalized AC15 features in bounded memory."""
    import zipfile

    with np.load(path, allow_pickle=False) as z:
        cid = z["ecg_id"]
        off = z["offsets"].astype(np.int64)

    check(
        len(np.unique(cid)) == len(cid) == len(ids),
        "Duplicate or missing IDs",
    )

    np.testing.assert_array_equal(
        np.sort(cid), np.sort(ids)
    )

    check(
        len(off) == len(cid)+1
        and off[0] == 0
        and off[-1] == BEATS
        and np.all(
            (np.diff(off) > 0)
            & (np.diff(off) <= 33)
        ),
        "Offsets",
    )

    lookup = {
        int(eid): i
        for i, eid in enumerate(ids)
    }

    a = np.empty(
        (len(ids), 12, 81),
        np.float32,
    )

    with zipfile.ZipFile(path) as z:
        with z.open("features.npy") as f:
            version = np.lib.format.read_magic(f)

            read = {
                (1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0,
            }[version]

            shape, fortran, dtype = read(f)

            check(
                shape == (BEATS, 12, 40)
                and not fortran
                and dtype == np.float32,
                "Wrong AC15 archive",
            )

            for eid, length in zip(cid, np.diff(off)):
                n = int(length)*12*40

                x = np.frombuffer(
                    f.read(n*4),
                    dtype=dtype,
                ).reshape(int(length), 12, 40)

                check(
                    np.isfinite(x).all(),
                    "Nonfinite AC15",
                )

                a[lookup[int(eid)]] = summary(x)

            check(
                not f.read(1),
                "Trailing feature data",
            )

    return a


def view(a, name):
    return a[:, VIEWS[name], :].reshape(len(a), -1)


def linear(x, y, c):
    """Fit a regularized readout with training-only scaling."""
    mean = x.mean(0, dtype=float)

    scale = np.maximum(
        x.std(0, dtype=float), .05
    )

    z = x - mean
    z /= scale

    np.clip(z, -6., 6., out=z)

    check(
        len(np.unique(y)) == 2,
        "Empty training class",
    )

    model = LogisticRegression(
        C=c,
        max_iter=1000,
        tol=1e-7,
        solver="lbfgs",
    ).fit(z, y)

    check(
        model.n_iter_.max() < 1000,
        "Readout did not converge",
    )

    return np.vstack([
        mean,
        scale,
        model.coef_[0],
        np.full_like(mean, model.intercept_[0]),
    ])


def apply(layer, x):
    mean, sd, coef, bias = layer

    return (
        np.clip((x-mean)/sd, -6., 6.) @ coef
        + bias[0]
    )


def logodds(p):
    return logit(
        np.clip(p, 1e-6, 1-1e-6)
    )


def design(heads, x, base, arm):
    """Combine morphology with frozen HYP information."""
    if arm == "pooled":
        score = apply(heads["pooled"], x)

    elif arm == "conditional":
        # Ground-truth STTC is never supplied at inference.
        gate = base[:, S].astype(float)

        a = expit(apply(heads["absent"], x))
        b = expit(apply(heads["present"], x))

        score = logodds(
            (1-gate)*a + gate*b
        )

    else:
        raise ValueError(arm)

    return np.column_stack([
        logodds(base[:, H].astype(float)),
        score,
    ])


def fit(x, y, e, cal, yc, ec, base):
    """Train morphology heads, then calibrate on fold 8."""
    masks = groups(y, e)

    masks["pooled"] = (
        masks["absent"] | masks["present"]
    )

    layers = {}

    for name in ("pooled", "absent", "present"):
        keep = masks[name]

        layers[name] = linear(
            x[keep],
            y[keep, H],
            .001,
        )

    cuts = {
        "base": cutoff(
            base[ec[:, H] & (yc[:, H] == 0), H]
        )
    }

    for name in ARMS[1:]:
        z = design(layers, cal, base, name)

        keep = ec[:, H]

        layer = linear(
            z[keep],
            yc[keep, H],
            .25,
        )

        layers["mix_" + name] = layer

        score = expit(apply(layer, z))

        cuts[name] = cutoff(
            score[keep & (yc[:, H] == 0)]
        )

    return layers, cuts


def predict(layers, x, base):
    """Modify HYP exclusively."""
    result = {"base": base.astype(float)}

    for arm in ARMS[1:]:
        p = base.astype(float).copy()

        z = design(layers, x, base, arm)

        p[:, H] = expit(
            apply(layers["mix_"+arm], z)
        )

        np.testing.assert_array_equal(
            np.delete(p, H, 1),
            np.delete(base, H, 1),
        )

        result[arm] = p

    return result


def evaluate(y, e, scores, cuts):
    """Separate frozen-cutoff and matched-ROC results."""
    rows = []

    baseline = (
        scores["base"][:, H] >= cuts["base"]
    )

    for name, p in scores.items():
        for group, mask in groups(y, e).items():
            a = y[mask, H].astype(bool)
            z = p[mask, H]

            pos, neg = z[a], z[~a]

            tp = int((pos >= cuts[name]).sum())
            fp = int((neg >= cuts[name]).sum())

            was_detected = baseline[mask][a]

            row = dict(
                arm=name,
                group=group,
                positives=len(pos),
                negatives=len(neg),
                gained=int((
                    ~was_detected
                    & (pos >= cuts[name])
                ).sum()),
                lost=int((
                    was_detected
                    & (pos < cuts[name])
                ).sum()),
                threshold=cuts[name],
                TP=tp,
                FP=fp,
                sensitivity=(
                    tp/len(pos) if len(pos) else np.nan
                ),
                specificity=(
                    1-fp/len(neg) if len(neg) else np.nan
                ),
            )

            if len(pos) and len(neg):
                row.update(
                    AP=average_precision_score(a, z),
                    AUROC=roc_auc_score(a, z),
                    Brier=np.mean((z-a)**2),
                    ROC_sens98=np.mean(
                        pos >= cutoff(neg)
                    ),
                )

            rows.append(row)

    return pd.DataFrame(rows)


def rank_plan(y, scores):
    """Cache tied-score groups for weighted resampling."""
    order = np.argsort(
        -scores, kind="stable"
    )

    starts = np.r_[
        0, np.flatnonzero(
            np.diff(scores[order])
        )+1
    ]

    target = y[order].astype(float)

    def metric(weights):
        w = weights[:, order]

        pos = np.add.reduceat(
            w*target, starts, axis=1
        )

        neg = np.add.reduceat(
            w*(1-target), starts, axis=1
        )

        tp, fp = pos.cumsum(1), neg.cumsum(1)

        pr = np.divide(
            tp, tp+fp,
            out=np.zeros_like(tp),
            where=(tp+fp) > 0,
        )

        total = tp[:, -1]

        ap = (pr*pos).sum(1)/total

        matched = np.where(
            50*fp <= fp[:, -1:],
            tp,
            0,
        ).max(1)/total

        valid = (
            (total > 0)
            & (fp[:, -1] > 0)
        )

        return (
            np.where(valid, ap, np.nan),
            np.where(valid, matched, np.nan),
        )

    return metric


def bootstrap(y, e, pid, scores, cuts, draws=DRAWS):
    """Paired patient bootstrap with simultaneous intervals."""
    masks = groups(y, e)

    pos = y[:, H] == 1

    overall = masks["overall"]
    absent = masks["absent"]

    _, inv = np.unique(
        pid, return_inverse=True
    )

    n = int(inv.max()+1)

    plans = {}

    for name, score in scores.items():
        z = score[:, H]

        plans[name] = (
            rank_plan(pos[overall], z[overall]),
            rank_plan(pos[absent], z[absent]),
            z >= cuts[name],
        )

    endpoints = [
        "AP_all",
        "AP_absent",
        "ROC_sens98_absent",
        "fixed_sens_absent",
        "fixed_spec_all",
        "fixed_sens_isolated",
        "fixed_sens_present",
        "fixed_spec_absent",
        "fixed_spec_present",
    ]

    contrasts = [
        ("conditional", "base"),
        ("conditional", "pooled"),
        ("pooled", "base"),
    ]

    def calc(w):
        values = {}

        for name, plan in plans.items():
            all_rank, sub_rank, detected = plan

            def rate(mask, hit):
                return (
                    w[:, mask & hit].sum(1)
                    / w[:, mask].sum(1)
                )

            sub_ap, sens98 = sub_rank(
                w[:, absent]
            )

            values[name] = np.column_stack([
                all_rank(w[:, overall])[0],
                sub_ap,
                sens98,
                rate(absent & pos, detected),
                rate(overall & ~pos, ~detected),
                rate(masks["isolated"], detected),
                rate(masks["present"] & pos, detected),
                rate(absent & ~pos, ~detected),
                rate(masks["present"] & ~pos, ~detected),
            ])

        return np.hstack([
            values[a]-values[b]
            for a, b in contrasts
        ])

    point = calc(
        np.ones((1, len(pid)))
    )[0]

    check(
        np.isfinite(point).all(),
        "Undefined primary endpoint",
    )

    rng = np.random.default_rng(SEED)
    chunks = []

    with np.errstate(
        invalid="ignore",
        divide="ignore",
    ):
        for start in range(0, draws, 64):
            w = rng.multinomial(
                n,
                np.full(n, 1/n),
                size=min(64, draws-start),
            )

            chunks.append(
                calc(w[:, inv].astype(float))
            )

    d = np.vstack(chunks)
    d = d[np.isfinite(d).all(1)]

    check(
        len(d) >= .95*draws,
        "Too few valid bootstrap draws",
    )

    sd = d.std(0, ddof=1)
    active = sd > 1e-12

    critical = (
        np.quantile(
            abs(
                (d[:, active]-point[active])
                / sd[active]
            ).max(1),
            .95,
        )
        if active.any() else 0.
    )

    half = np.where(
        active,
        critical*sd,
        np.nan,
    )

    names = [
        (a, b, k)
        for a, b in contrasts
        for k in endpoints
    ]

    report = pd.DataFrame(
        names,
        columns=[
            "candidate", "reference", "metric"
        ],
    )

    report["delta"] = point
    report["lower"] = point-half
    report["upper"] = point+half
    report["valid_draws"] = len(d)

    return report, d


def load_predictions(path):
    """Check U3-C seed alignment and full-lead bypass."""
    with np.load(path, allow_pickle=False) as z:
        for k, a in [
            ("classes", CLASSES),
            ("configs", CONFIGS),
            ("seeds", range(42, 47)),
        ]:
            np.testing.assert_array_equal(z[k], a)

        ids, pid, y, e = (
            z[k] for k in (
                "ecg_id",
                "patient_id",
                "actual",
                "eligible",
            )
        )

        names = z["strategies"].tolist()

        pred = {}
        store = z["seed_probabilities"]

        check(
            store.shape == (
                len(names), 5, 6, len(ids), 5
            ),
            "Seed shape",
        )

        check(
            len(set(names)) == len(names),
            "Duplicate arm names",
        )

        check(
            y.shape == e.shape == (len(ids), 5)
            and pid.shape == ids.shape,
            "Cohort shape",
        )

        for arm in ("frozen", "distilled"):
            p = z[arm]

            check(
                p.shape == (6, len(ids), 5)
                and np.isfinite(p).all()
                and (p >= 0).all()
                and (p <= 1).all(),
                "Bad probabilities",
            )

            np.testing.assert_allclose(
                store[names.index(arm)].mean(0),
                p,
                atol=1e-7,
                rtol=0,
            )

            pred[arm] = p

        np.testing.assert_allclose(
            pred["frozen"][0],
            pred["distilled"][0],
            atol=2e-6,
        )

    check(
        e.dtype == bool
        and np.isin(y[e], [0, 1]).all(),
        "Label schema",
    )

    check(
        np.isfinite(pid).all()
        and len(np.unique(ids)) == len(ids),
        "Invalid identities",
    )

    return ids, pid, y, e, dict(
        all12=pred["frozen"][0],
        I=pred["distilled"][1],
        II=pred["distilled"][2],
    )


def decision(table, stats):
    """Apply the predefined internal advancement criteria."""
    rows = table.set_index(["arm", "group"])

    changes = stats.set_index([
        "candidate", "reference", "metric"
    ])

    result = []

    for arm, controls in [
        ("pooled", ["base"]),
        ("conditional", ["base", "pooled"]),
    ]:
        tests = {
            "overall_spec_at_least_98":
                rows.loc[
                    (arm, "overall"), "specificity"
                ] >= .98
        }

        for control in controls:
            for m in (
                "ROC_sens98_absent",
                "fixed_sens_absent",
            ):
                tests[m+" gain vs "+control] = (
                    changes.loc[
                        (arm, control, m), "lower"
                    ] > 0
                )

        for m in (
            "AP_all",
            "fixed_sens_present",
            "fixed_sens_isolated",
            "fixed_spec_absent",
        ):
            tests[m+" no observed loss vs base"] = (
                changes.loc[
                    (arm, "base", m), "delta"
                ] >= 0
            )

        failed = [
            k for k, ok in tests.items()
            if not ok
        ]

        result.append(dict(
            arm=arm,
            advance_to_independent_test=not failed,
            failed=", ".join(failed),
        ))

    return pd.DataFrame(result)


def audit_baseline(ref, y, e, p):
    """Reproduce frozen HYP ranking metrics and U1-E method."""
    np.testing.assert_allclose(
        ref.loc[
            "overall", ["AUROC", "AP"]
        ].astype(float),
        [.911621, .692238],
        atol=1e-6,
        rtol=0,
    )

    for g in ("absent", "present"):
        keep = groups(y, e)[g]

        fpr, tpr, _ = roc_curve(
            y[keep, H],
            p[keep, H],
            drop_intermediate=False,
        )

        np.testing.assert_allclose(
            ref.loc[g, "ROC_sens98"],
            tpr[fpr <= .02].max(),
        )


def frozen_calibration(ids, pid, y, e, cal):
    """Replay original frozen models when U3-C is unavailable."""
    from experiments.representation import (
        u3_cross_lead_distillation as u
    )

    check(
        ORIGINAL == u.SOURCE
        and SSL.parent == u.u2.SOURCE,
        "Frozen source mismatch",
    )

    with np.load(SCREEN, allow_pickle=False) as z:
        for k, a in [
            ("ecg_id", ids[cal]),
            ("patient_id", pid[cal]),
            ("actual", y[cal]),
            ("eligible", e[cal]),
            ("classes", CLASSES),
            ("configs", CONFIGS),
        ]:
            np.testing.assert_array_equal(z[k], a)

        previous = z["frozen"][0]

    with np.load(DEV, allow_pickle=False) as z:
        offsets = z["offsets"].astype(np.int64)

    x = np.load(
        ORIGINAL,
        mmap_mode="r",
        allow_pickle=False,
    )

    check(
        x.shape == (192709, 12, 40)
        and x.dtype == np.float32,
        "Original encoding",
    )

    check(
        len(offsets) == len(ids)+1
        and offsets[0] == 0
        and offsets[-1] == len(x)
        and np.all(
            (np.diff(offsets) > 0)
            & (np.diff(offsets) <= 33)
        ),
        "Offsets",
    )

    scores = []

    for seed in range(42, 47):
        model = u.u2.load_frozen(seed).eval()

        score = u.infer(
            model, x, offsets, np.flatnonzero(cal)
        )[0]

        check(
            np.isfinite(score).all()
            and np.all((score >= 0) & (score <= 1)),
            "Score",
        )

        if seed == 42:
            np.testing.assert_allclose(
                score, previous,
                atol=2e-6, rtol=2e-6,
            )

        scores.append(score)

        del model

        print("FROZEN | fold 8", seed)

    return {
        "all12": np.mean(scores, axis=0)
    }


def experiment(source, trained, out):
    out.mkdir(parents=True, exist_ok=False)

    with np.load(DEV, allow_pickle=False) as z:
        ids, pid, y, e, folds = (
            z[k] for k in (
                "ecg_id",
                "patient_id",
                "actual",
                "eligible",
                "folds",
            )
        )

    check(
        np.isfinite(pid).all(),
        "Missing patients",
    )

    tr, cal = folds <= 7, folds == 8

    check(
        (tr.sum(), cal.sum()) == (14953, 2129)
        and np.isin(folds, range(1, 9)).all(),
        "Splits",
    )

    check(
        e.dtype == bool
        and np.isin(y[e], [0, 1]).all(),
        "Eligibility",
    )

    check(
        not np.intersect1d(
            pid[tr], pid[cal]
        ).size,
        "Patient overlap",
    )

    y = np.where(e, y, 0)

    if source is None:
        p8 = frozen_calibration(
            ids, pid, y, e, cal
        )

    else:
        a, b, c, d, p8 = load_predictions(
            trained/"fold8_predictions.npz"
        )

        for actual, ref in zip(
            (a, b, c, d),
            (ids[cal], pid[cal], y[cal], e[cal]),
        ):
            np.testing.assert_array_equal(
                actual, ref
            )

    # Only identifiers are read for cohort alignment here.
    with np.load(SSL, allow_pickle=False) as z:
        eval_ids = z["ecg_id"]
        eval_pid = z["patient_id"]

    check(
        len(np.unique(eval_pid)) == 1917
        and len(eval_ids) == 2146,
        "Fold 9 size",
    )

    check(
        not np.intersect1d(pid, eval_pid).size,
        "Validation leakage",
    )

    check(
        len(np.unique(
            np.r_[ids, eval_ids]
        )) == 19228,
        "Duplicate ECG IDs",
    )

    print(
        "PASS | 14,953 training / 2,129 calibration "
        "/ 2,146 validation ECGs"
    )

    all_x = features(
        np.r_[ids, eval_ids],
        CACHE,
    )

    dev = all_x[:len(ids)]

    saved = {}

    # Freeze all fitted heads and thresholds before scoring fold 9.
    for name in p8:
        x = view(dev, name)

        layers, cuts = fit(
            x[tr], y[tr], e[tr],
            x[cal], y[cal], e[cal],
            p8[name],
        )

        saved[name] = layers, cuts

        np.savez_compressed(
            out/f"{name}_head.npz",
            **layers,
            thresholds=[cuts[k] for k in ARMS],
            arms=ARMS,
            leads=VIEWS[name],
        )

        print(
            "LOCKED |",
            name,
            "HYP cutoffs",
            cuts,
        )

    del dev, x

    with np.load(SSL, allow_pickle=False) as z:
        ids9, pid9, y9, e9 = (
            z[k] for k in (
                "ecg_id",
                "patient_id",
                "actual",
                "eligible",
            )
        )

        np.testing.assert_array_equal(
            z["classes"], CLASSES
        )

        np.testing.assert_array_equal(
            z["seeds"], range(42, 47)
        )

        full = z["probabilities"]

        np.testing.assert_allclose(
            full,
            z["seed_probabilities"].mean(0),
            atol=1e-7,
            rtol=0,
        )

    check(
        e9.dtype == bool
        and np.isin(y9[e9], [0, 1]).all(),
        "Fold 9 labels",
    )

    check(
        full.shape == (2146, 5)
        and np.isfinite(full).all()
        and np.isfinite(pid9).all()
        and np.all((full >= 0) & (full <= 1)),
        "Fold 9 ensemble",
    )

    p9 = {}

    if source is not None:
        a, b, c, d, p9 = load_predictions(
            source/"validation/fold9_predictions.npz"
        )

        for actual, ref in zip(
            (a, b, c, d),
            (ids9, pid9, y9, e9),
        ):
            np.testing.assert_array_equal(
                actual, ref
            )

        np.testing.assert_allclose(
            full, p9["all12"],
            atol=1e-6, rtol=1e-6,
        )

    p9["all12"] = full

    for mask, expected in zip(
        groups(y9, e9).values(),
        [(2145, 268), (1618, 136), (515, 129)],
    ):
        check(
            (
                int(mask.sum()),
                int(y9[mask, H].sum()),
            ) == expected,
            "HYP group mismatch",
        )

    tables = []

    for name, (layers, cuts) in saved.items():
        scores = predict(
            layers,
            view(
                all_x[len(ids):], name
            ).astype(float),
            p9[name],
        )

        np.savez_compressed(
            out/f"{name}_predictions.npz",
            ecg_id=ids9,
            patient_id=pid9,
            actual=y9,
            eligible=e9,
            classes=CLASSES,
            **scores,
        )

        table = evaluate(
            y9, e9, scores, cuts
        )

        table.insert(0, "view", name)
        tables.append(table)

        print("=== HYP", name, "===")

        print(
            table[[
                "arm", "group", "positives",
                "TP", "FP", "gained", "lost",
                "sensitivity", "specificity",
                "AP", "ROC_sens98",
            ]].round(4).to_string(index=False)
        )

        if name == "all12":
            ref = table[
                table.arm == "base"
            ].set_index("group")

            audit_baseline(
                ref, y9, e9, p9[name]
            )

            print(
                "PASS | Frozen HYP baseline and U1-E ROC method."
            )

            print(
                "Running 10,000 paired patient resamples..."
            )

            stats, draws = bootstrap(
                y9, e9, pid9, scores, cuts
            )

            stats.to_csv(
                out/"paired.csv",
                index=False,
            )

            np.savez_compressed(
                out/"draws.npz",
                deltas=draws,
            )

            print(
                "=== ALL12 | 27 jointly adjusted contrasts ==="
            )

            print(
                stats.round(5).to_string(index=False)
            )

            rule = decision(table, stats)

            rule.to_csv(
                out/"decision.csv",
                index=False,
            )

            print(
                "=== H6 | INTERNAL ADVANCEMENT CRITERIA ==="
            )

            print(rule.to_string(index=False))

    pd.concat(tables).to_csv(
        out/"summary.csv",
        index=False,
    )

    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--source",
        type=Path,
        help="Completed U3-C run directory",
    )

    parser.add_argument(
        "--full-only",
        action="store_true",
        help="Use original checkpoints and skip U3-C",
    )

    parser.add_argument(
        "--trained",
        type=Path,
        help="Original train directory for resumed U3-C",
    )

    parser.add_argument(
        "--worker",
        type=Path,
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args()

    if args.worker:
        with threadpool_limits(limits=1):
            experiment(
                args.source,
                args.trained,
                args.worker,
            )
        return

    check(
        not (
            args.full_only
            and (args.trained or args.source)
        ),
        "Conflicting run modes",
    )

    sources = (
        [args.source]
        if args.source
        else sorted(
            (R/"u3_confirmation_v1").glob("*")
        )
    )

    sources = [
        s for s in sources
        if (
            s/"validation/fold9_predictions.npz"
        ).is_file()
        and (
            (args.trained or s/"train")
            / "fold8_predictions.npz"
        ).is_file()
        and (
            s/"validation/fold9_paired_statistics.csv"
        ).is_file()
    ]

    out = ROOT/datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    command = [
        sys.executable,
        "-B", "-u", "-m",
        __spec__.name,
        "--worker", str(out),
    ]

    inputs = [
        DEV,
        CACHE,
        SSL,
        Path("docs/experiments/H6.md"),
    ]

    if args.full_only or (
        not sources
        and not args.source
        and not args.trained
    ):
        print(
            "H6 | Original frozen checkpoints, 12 leads only",
            flush=True,
        )

        command.append("--full-only")

        inputs += [
            ORIGINAL,
            SCREEN,
            *[
                SSL.parent/f"C_ssl_seed{i}.pt"
                for i in range(42, 47)
            ],
        ]

    else:
        check(
            len(sources) == 1,
            f"Expected one complete U3-C run. "
            f"Specify --source. Found {sources}",
        )

        source = sources[0]
        trained = args.trained or source/"train"

        print(
            "H6 | Full ensemble and exploratory U3-C leads",
            source,
            flush=True,
        )

        command.extend([
            "--source", str(source),
            "--trained", str(trained),
        ])

        inputs += [
            trained/"fold8_predictions.npz",
            source/"validation/fold9_predictions.npz",
        ]

    record = run(
        Path.cwd(),
        command,
        inputs,
        [out],
        "results/_provenance",
        seeds=[42, 43, 44, 45, 46, SEED],
    )

    if record["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
