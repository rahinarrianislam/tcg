"""Development benchmarks for the verified physiological Transformer."""

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from experiments.unified_transformer import (
    physiological_inference as model,
    verify_physiological_inference as v,
)


RUNS = Path.home() / "tcg-runs"
ROOT = v.ROOT

BUNDLE = ROOT / "results/physiological_transformer/v1"
OUT = ROOT / "results/physiological_benchmark/v1"

DRAWS = 10000

LATEST = "TCG_92_physiological"
ORIGINAL = "TCG_92_original"

FEATURES = (
    "GE_features",
    "Glasgow_features",
    "ECGDeli_features",
)

CLINICAL = (
    "1AVB", "AFIB", "CLBBB", "CRBBB",
    "IRBBB", "IVCD", "LAFB", "LAO/LAE",
    "LVH", "PAC", "SBRAD", "STACH",
)

METRICS = ("AUROC", "AP")
require = v.require


def read(path, hashes):
    hashes[path] = v.digest(path)
    return v.read(path)


def aligned(z, ids, patients, codes, y):
    j = v.align(z["ecg_id"], ids)

    np.testing.assert_array_equal(
        z["patient_id"][j], patients
    )

    np.testing.assert_array_equal(
        z["codes"].astype(str), codes
    )

    np.testing.assert_array_equal(
        z["target"][j], y
    )

    return j


def plan(y, score, patient):
    order = np.argsort(-score, kind="stable")

    s = score[order]
    y = y[order]
    p = patient[order]

    starts = np.r_[
        0,
        np.flatnonzero(s[1:] != s[:-1]) + 1
    ]

    ends = np.r_[starts[1:], len(s)]

    positives = np.add.reduceat(
        y.astype(np.int32), starts
    )

    keep = positives > 0
    stops = positives.cumsum()[keep]

    return (
        p,
        p[y],
        starts[keep],
        ends[keep],
        stops - positives[keep],
        stops,
    )


def weighted(plan_, w):
    ids, positives, start, end, ps, pe = plan_

    def prefix(index):
        out = np.zeros(
            (len(w), len(index) + 1),
            dtype=np.int32,
        )

        np.cumsum(
            w[:, index],
            axis=1,
            dtype=np.int32,
            out=out[:, 1:],
        )

        return out

    all_cum = prefix(ids)
    pos_cum = prefix(positives)

    npos = pos_cum[:, -1]
    nneg = all_cum[:, -1] - npos

    wp = pos_cum[:, pe] - pos_cum[:, ps]
    total = all_cum[:, end]

    tie_neg = total - all_cum[:, start] - wp

    below = (
        nneg[:, None]
        - (total - pos_cum[:, pe])
    )

    numerator = (
        wp * (below + 0.5 * tie_neg)
    ).sum(1)

    precision = np.divide(
        pos_cum[:, pe],
        total,
        out=np.zeros_like(total, dtype=float),
        where=total > 0,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([
            numerator / (npos.astype(float) * nneg),
            (wp * precision).sum(1) / npos,
        ])


def tests():
    rng = np.random.default_rng(19)
    checks = 0

    for _ in range(300):
        n = int(rng.integers(10, 100))

        patient = rng.integers(0, 13, n)
        y = rng.random(n) < .3
        score = rng.integers(0, 7, n).astype(float)

        w = rng.integers(
            0, 4, (5, 13), dtype=np.int16
        )

        actual = weighted(
            plan(y, score, patient), w
        )

        for i, row in enumerate(w):
            weight = row[patient]

            if (
                weight[y].sum() == 0
                or weight[~y].sum() == 0
            ):
                continue

            expected = [
                roc_auc_score(
                    y, score, sample_weight=weight
                ),
                average_precision_score(
                    y, score, sample_weight=weight
                ),
            ]

            np.testing.assert_allclose(
                actual[i], expected,
                atol=1e-12, rtol=0,
            )

            checks += 1

    print(
        "PASS | Randomized weighted metric comparisons:",
        checks,
    )


def metrics(y, p):
    require(
        y.shape == p.shape
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all(),
        "Invalid scores",
    )

    rows = np.full((y.shape[1], 2), np.nan)

    for j in np.flatnonzero(
        y.any(0) & (~y).any(0)
    ):
        rows[j] = (
            roc_auc_score(y[:, j], p[:, j]),
            average_precision_score(y[:, j], p[:, j]),
        )

    return rows


def weights(rng, n, size):
    return rng.multinomial(
        n,
        np.full(n, 1/n),
        size=size,
    ).astype(np.int16)


def intervals(point, draws, names, labels, out):
    draws = draws.reshape(len(draws), -1)
    point = point.ravel()

    se = draws.std(0, ddof=1)

    z = np.divide(
        draws - point,
        se,
        out=np.zeros_like(draws),
        where=se > 1e-15,
    )

    critical = np.quantile(
        np.max(abs(z), axis=1), .95
    )

    lo = point - critical*se
    hi = point + critical*se

    table = pd.DataFrame({
        "contrast": np.repeat(names, len(labels)),
        "metric": list(labels)*len(names),
        "difference": point,
        "lower": lo,
        "upper": hi,
        "result": np.where(
            lo > 0,
            "higher",
            np.where(hi < 0, "lower", "inconclusive"),
        ),
    })

    table.to_csv(
        out.with_suffix(".csv"), index=False
    )

    np.savez_compressed(
        out.with_suffix(".npz"),
        draws=draws,
        point=point,
        critical=critical,
        lower=lo,
        upper=hi,
        contrast=table.contrast.to_numpy(dtype=str),
        metric=table.metric.to_numpy(dtype=str),
    )

    print(table.round(6).to_string(index=False))
    print("Simultaneous critical value:", critical)


def ranking_bootstrap(y, scores, patients, support, out):
    _, patient = np.unique(
        patients, return_inverse=True
    )

    n = patient.max() + 1
    names = list(scores)
    cols = np.flatnonzero(support)

    plans = [
        [
            plan(y[:, j], scores[k][:, j], patient)
            for j in cols
        ]
        for k in names
    ]

    point = np.stack([
        metrics(
            y[:, cols], scores[k][:, cols]
        ).mean(0)
        for k in names
    ])

    # Reproduce the unweighted point estimates.
    for i, rows in enumerate(plans):
        actual = np.stack([
            weighted(
                a, np.ones((1, n), np.int16)
            )[0]
            for a in rows
        ]).mean(0)

        np.testing.assert_allclose(
            actual, point[i],
            atol=1e-12, rtol=0,
        )

    draws = []
    rng = np.random.default_rng(20270119)

    accepted = rejected = 0

    while accepted < DRAWS:
        w = weights(
            rng, n, min(64, DRAWS - accepted)
        )

        r = np.stack([
            np.stack([
                weighted(a, w) for a in rows
            ]).mean(0)
            for rows in plans
        ], axis=1)

        good = np.isfinite(r).all(axis=(1, 2))

        rejected += int((~good).sum())
        r = r[good]

        draws.append(r[:, :1] - r[:, 1:])
        accepted += len(r)

        require(
            rejected < DRAWS,
            "Insufficient valid bootstrap draws",
        )

        if accepted % 1024 == 0 or accepted == DRAWS:
            print(
                "Ranking bootstrap",
                accepted, "/", DRAWS,
                flush=True,
            )

    print("Rejected draws:", rejected)

    intervals(
        point[:1] - point[1:],
        np.concatenate(draws),
        [f"{LATEST}-{k}" for k in names[1:]],
        METRICS,
        out,
    )


def cutoff(negative, allowed):
    ordered = np.sort(negative)[::-1]

    require(
        len(ordered) > 0
        and 0 <= allowed <= len(ordered),
        "Invalid FP budget",
    )

    if allowed == len(ordered):
        return -np.inf

    cut = np.nextafter(ordered[allowed], np.inf)

    require(
        (negative >= cut).sum() <= allowed,
        "Tied threshold",
    )

    return cut


def clinical(ids, patients, codes, y, scores, hashes, out):
    folder = RUNS / "u11b1-retry.6uorOK"

    man = folder / "manifest.json"
    hashes[man] = v.digest(man)

    path = folder / "paired_predictions.npz"
    z = read(path, hashes)

    require(
        json.loads(man.read_text())["output_sha256"]
        == hashes[path],
        "Native GE archive hash",
    )

    np.testing.assert_array_equal(
        z["codes"].astype(str), CLINICAL
    )

    cols = np.array([
        list(codes).index(code)
        for code in CLINICAL
    ])

    y = y[:, cols]

    order = aligned(
        z, ids, patients, CLINICAL, y
    )

    ge = z["ge_definite"][order].astype(bool)

    np.testing.assert_array_equal(
        ge, z["certainty"][order] == 100
    )

    fold = z["fold"][order]

    _, patient = np.unique(
        patients, return_inverse=True
    )

    n = patient.max() + 1
    assignment = np.empty(n, int)

    assignment[
        np.random.default_rng(
            20261231
        ).permutation(n)
    ] = np.arange(n) % 5

    np.testing.assert_array_equal(
        fold, assignment[patient]
    )

    decisions = {"GE_12SL": ge}

    cuts, rows = [], []

    for name, value in scores.items():
        value = value[:, cols].astype(float)
        decision = np.zeros_like(ge)

        # Estimate each FP budget on four patient groups.
        for f in range(5):
            for j, code in enumerate(CLINICAL):
                neg = (fold != f) & ~y[:, j]
                allowed = int(ge[neg, j].sum())

                t = cutoff(value[neg, j], allowed)

                decision[fold == f, j] = (
                    value[fold == f, j] >= t
                )

                cuts.append(
                    (name, f, code, allowed, t)
                )

        decisions[name] = decision

        for j, code in enumerate(CLINICAL):
            rows.append((
                name,
                code,
                roc_auc_score(y[:, j], value[:, j]),
                average_precision_score(
                    y[:, j], value[:, j]
                ),
                roc_auc_score(
                    y[:, j], value[:, j], max_fpr=.01
                ),
            ))

    pd.DataFrame(
        cuts,
        columns=[
            "system", "fold", "code",
            "FP_budget", "threshold",
        ],
    ).to_csv(out/"clinical_cutoffs.csv", index=False)

    ranking = pd.DataFrame(
        rows,
        columns=["system", "code", "AUROC", "AP", "pAUC01"],
    )

    ranking.to_csv(
        out/"clinical_ranking.csv", index=False
    )

    rows = []

    for name, d in decisions.items():
        tp = (y & d).sum(0)
        fp = (~y & d).sum(0)

        fn = y.sum(0) - tp
        tn = (~y).sum(0) - fp

        for j, code in enumerate(CLINICAL):
            rows.append((
                name, code,
                tp[j], fp[j], fn[j], tn[j],
                tp[j]/(tp[j]+fn[j]),
                tn[j]/(tn[j]+fp[j]),
            ))

    table = pd.DataFrame(
        rows,
        columns=[
            "system", "code", "TP", "FP", "FN", "TN",
            "sensitivity", "specificity",
        ],
    )

    table.to_csv(
        out/"clinical_metrics.csv", index=False
    )

    macro = table.groupby("system")[
        ["sensitivity", "specificity"]
    ].mean()

    np.testing.assert_allclose(
        macro.loc["GE_12SL"],
        [.601203, .977558],
        atol=1e-6, rtol=0,
    )

    np.testing.assert_allclose(
        macro.loc[ORIGINAL],
        [.548439, .977080],
        atol=1e-6, rtol=0,
    )

    print("\n=== NATIVE GE 12SL | 12 CLINICAL ENDPOINTS ===")
    print(macro.round(6).to_string())

    print("\n=== DIAGNOSIS-SPECIFIC SENSITIVITY ===")

    print(
        table.pivot(
            index="code",
            columns="system",
            values="sensitivity",
        ).round(6).to_string()
    )

    print("\n=== CLINICAL RANKING ===")

    print(
        ranking.groupby("system")[
            ["AUROC", "AP", "pAUC01"]
        ].mean().round(6).to_string()
    )

    names = [
        LATEST,
        "GE_12SL",
        ORIGINAL,
        "Joint_Physiological",
    ]

    count = np.stack([
        y,
        ~y,
        *[
            a
            for k in names
            for a in (
                y & decisions[k],
                ~y & ~decisions[k],
            )
        ],
    ], axis=1)

    totals = np.zeros(
        (n, count.shape[1], y.shape[1]),
        dtype=float,
    )

    np.add.at(totals, patient, count)

    def rates(s):
        with np.errstate(
            divide="ignore", invalid="ignore"
        ):
            return (
                s[:, 2:].reshape(
                    -1, len(names), 2, len(CLINICAL)
                )
                / s[:, None, :2, :]
            ).mean(-1)

    point = rates(totals.sum(0)[None])[0]

    np.testing.assert_allclose(
        point,
        macro.loc[names].to_numpy(),
        atol=1e-12, rtol=0,
    )

    rng = np.random.default_rng(20270120)

    draws = []
    accepted = rejected = 0

    while accepted < DRAWS:
        w = weights(
            rng, n, min(128, DRAWS - accepted)
        )

        r = rates(
            (w @ totals.reshape(n, -1)).reshape(
                len(w), *totals.shape[1:]
            )
        )

        ok = np.isfinite(r).all(axis=(1, 2))

        rejected += int((~ok).sum())
        r = r[ok]

        draws.append(r[:, :1] - r[:, 1:])
        accepted += len(r)

        require(
            rejected < DRAWS,
            "Insufficient valid clinical draws",
        )

        if accepted % 2048 == 0 or accepted == DRAWS:
            print(
                "Clinical bootstrap",
                accepted, "/", DRAWS,
                flush=True,
            )

    print("\n=== PATIENT-CLUSTERED CLINICAL CONTRASTS ===")

    intervals(
        point[:1] - point[1:],
        np.concatenate(draws),
        [f"{LATEST}-{k}" for k in names[1:]],
        ("sensitivity", "specificity"),
        out/"clinical_intervals",
    )

    np.savez_compressed(
        out/"clinical_predictions.npz",
        ecg_id=ids,
        patient_id=patients,
        codes=list(CLINICAL),
        target=y,
        fold=fold,
        systems=np.array(names),
        decisions=np.stack([
            decisions[k] for k in names
        ]),
    )


def run(out, hashes):
    path = BUNDLE/"model.pt"
    hashes[path] = v.digest(path)

    proof = BUNDLE/"verification.json"
    hashes[proof] = v.digest(proof)

    require(
        json.loads(proof.read_text())["model_sha256"]
        == hashes[path],
        "Model export hash",
    )

    engine = model.PhysiologicalEnsemble.from_checkpoint(
        path
    )

    class Collector:
        codes = engine.codes
        ids, blocks = [], []

        def __call__(self, records):
            result = engine(records)

            self.ids.extend(r[0] for r in records)
            self.blocks.append(result["enhanced"])

            return result

    collected = Collector()

    report = v.replay(
        RUNS, collected, hashes
    )

    ids = np.asarray(collected.ids)
    p = np.concatenate(collected.blocks)

    require(
        p.shape == (2173, 92),
        "Unexpected score shape",
    )

    ref = read(
        RUNS/"physiological_integration_reference_v1/predictions.npz",
        hashes,
    )

    order = v.align(ref["ecg_id"], ids)
    codes = np.asarray(engine.codes)

    np.testing.assert_array_equal(
        ref["codes"].astype(str), codes
    )

    patients = ref["patient_id"][order]
    y = ref["target"][order].astype(bool)

    old = ref["original"][order]

    memory = read(
        RUNS/"u16d2.iiDH5I/predictions.npz",
        hashes,
    )

    m = aligned(
        memory, ids, patients, codes[:71], y[:, :71]
    )

    arms = memory["arms"].astype(str).tolist()

    historical = {
        k: memory["probabilities"][arms.index(k), m]
        for k in (
            "memory_real",
            "U16C_combined_real",
            "U15_joint_real",
        )
    }

    v.compare(
        "Memory candidate native reproduction",
        p[:, :71],
        historical["memory_real"],
        5e-6,
    )

    support = memory["supported"].astype(bool)

    require(
        support.sum() == 35,
        "Historical supported35",
    )

    np.savez_compressed(
        out/"predictions.npz",
        ecg_id=ids,
        patient_id=patients,
        codes=codes,
        target=y,
        probabilities=p,
        original=old,
        supported_native=support,
    )

    a = metrics(y, p)
    b = metrics(y, old)

    native = np.arange(92) < 71
    evaluable = y.any(0) & (~y).any(0)

    require(
        evaluable.sum() == 83
        and evaluable[:71].all(),
        "Expanded coverage",
    )

    groups = {
        "Supported35": np.r_[support, np.zeros(21, bool)],
        "Native71": native,
        "Additional12": ~native & evaluable,
        "Evaluable83": evaluable,
    }

    print("\n=== FULL DEVELOPMENT | 92 OUTPUTS ===")

    for name, mask in groups.items():
        print(
            name,
            "AUROC/AP", a[mask].mean(0).round(6),
            "delta", (a[mask]-b[mask]).mean(0).round(6),
        )

    pd.DataFrame({
        "code": codes,
        "positive": y.sum(0),
        "prevalence": y.mean(0),
        "positive_patients": [
            len(np.unique(patients[y[:, j]]))
            for j in range(92)
        ],
        "AUROC": a[:, 0],
        "AP": a[:, 1],
        "original_AUROC": b[:, 0],
        "original_AP": b[:, 1],
    }).to_csv(out/"expanded_metrics.csv", index=False)

    common = read(
        RUNS/"u15g2.p2OfXK/matched_predictions.npz",
        hashes,
    )

    j = v.align(ids, common["ecg_id"])

    require(
        len(j) == 2172
        and len(np.unique(patients[j])) == 1881,
        "Common cohort",
    )

    np.testing.assert_array_equal(
        common["patient_id"], patients[j]
    )

    np.testing.assert_array_equal(
        common["codes"].astype(str), codes[:71]
    )

    np.testing.assert_array_equal(
        common["target"], y[j, :71]
    )

    np.testing.assert_array_equal(
        common["supported"], support
    )

    train = common["training_ecg_id"]

    require(
        len(train) == len(np.unique(train)) == 15236
        and not np.intersect1d(train, ids).size,
        "Comparator train/evaluation isolation",
    )

    systems = common["systems"].astype(str).tolist()
    yy = y[j, :71]

    scores = {
        LATEST: p[j, :71],
        ORIGINAL: old[j, :71],
    }

    for name in FEATURES + ("Joint_Physiological",):
        scores[name] = common["probabilities"][
            systems.index(name)
        ]

    v.compare(
        "U15 matched historical archive",
        scores["Joint_Physiological"],
        historical["U15_joint_real"][j],
        5e-6,
    )

    scores["U16C_combined_real"] = historical[
        "U16C_combined_real"
    ][j]

    print("\n=== MATCHED FEATURE AND TRANSFORMER BENCHMARK ===")

    measured = {
        name: metrics(yy, value)
        for name, value in scores.items()
    }

    table = pd.DataFrame([
        (
            *measured[name][support].mean(0),
            *measured[name].mean(0),
        )
        for name in scores
    ], index=list(scores), columns=[
        "AUROC35", "AP35", "AUROC71", "AP71",
    ])

    table.to_csv(out/"macro.csv")

    expected = [
        [.927786, .545574],
        [.947566, .567037],
        [.945568, .561519],
    ]

    np.testing.assert_allclose(
        table.loc[list(FEATURES), ["AUROC35", "AP35"]],
        expected,
        atol=1e-6, rtol=0,
    )

    print(
        table.sort_values(
            "AP35", ascending=False
        ).round(6).to_string()
    )

    rows = []

    for name, value in measured.items():
        for k, (auc, ap) in enumerate(value):
            rows.append((
                name,
                codes[k],
                support[k],
                int(yy[:, k].sum()),
                auc,
                ap,
            ))

    results = pd.DataFrame(
        rows,
        columns=[
            "system", "code", "supported",
            "positive", "AUROC", "AP",
        ],
    )

    results.to_csv(
        out/"matched_metrics.csv", index=False
    )

    ap = results[results.supported].pivot(
        index="code",
        columns="system",
        values="AP",
    )

    ap["Glasgow_gap"] = (
        ap["Glasgow_features"] - ap[LATEST]
    )

    ap["macro_gap_contribution"] = (
        ap["Glasgow_gap"]/35
    )

    ap.sort_values(
        "Glasgow_gap", ascending=False
    ).to_csv(out/"AP_deficits.csv")

    print("\n=== LARGEST AP DEFICITS AGAINST GLASGOW ===")

    print(
        ap.sort_values(
            "Glasgow_gap", ascending=False
        )[
            [LATEST, *FEATURES, "Glasgow_gap"]
        ].head(12).round(6).to_string()
    )

    np.savez_compressed(
        out/"matched_predictions.npz",
        ecg_id=ids[j],
        patient_id=patients[j],
        codes=codes[:71],
        target=yy,
        supported=support,
        systems=list(scores),
        probabilities=np.stack(list(scores.values())),
    )

    print("\n=== SUPPORTED35 SIMULTANEOUS CONTRASTS ===")

    ranking_bootstrap(
        yy,
        scores,
        patients[j],
        support,
        out/"ranking_intervals",
    )

    clinical(
        ids,
        patients,
        codes,
        y,
        {
            LATEST: p[:, :71],
            ORIGINAL: old[:, :71],
            "Joint_Physiological": historical[
                "U15_joint_real"
            ],
        },
        hashes,
        out,
    )

    return report


def main():
    torch.set_num_threads(2)

    tests()

    require(
        not OUT.exists(),
        f"Existing result preserved: {OUT}",
    )

    hashes = {
        Path(__file__).resolve(): v.digest(__file__),
        Path(model.__file__).resolve(): v.digest(model.__file__),
        Path(v.__file__).resolve(): v.digest(v.__file__),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=OUT.parent
    ) as temporary:
        work = Path(temporary)/"v1"
        work.mkdir()

        report = run(work, hashes)

        require(
            all(
                v.digest(p) == sha
                for p, sha in hashes.items()
            ),
            "Source artifact changed",
        )

        (work/"manifest.json").write_text(
            json.dumps({
                "git": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=ROOT,
                    text=True,
                ).strip(),
                "input_sha256": {
                    str(p): sha
                    for p, sha in hashes.items()
                },
                "replay": report,
                "draws": DRAWS,
                "scope": (
                    "Fold 8 development only. Fixed scores "
                    "and patient-disjoint GE thresholds. "
                    "Clinical uncertainty conditional on "
                    "fixed out-of-fold decisions."
                ),
                "outputs": {
                    p.name: v.digest(p)
                    for p in work.iterdir()
                    if p.is_file()
                },
            }, indent=2)+"\n"
        )

        require(
            not OUT.exists(),
            "Output already exists",
        )

        work.rename(OUT)

    print("PASS | All native and expanded outputs")
    print("PASS | Common-cohort ranking comparison")
    print("PASS | Native 12SL clinical comparison")
    print("PASS | Original artifacts unchanged")
    print("PASS | No training or held-out evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
