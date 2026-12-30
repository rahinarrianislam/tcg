"""Paired native statement statistics and recovery analysis."""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from experiments.representation import u10a2_unified as a
from reproducibility.provenance import run

ROOT = a.ROOT
RUN = (
    ROOT / "results/u10a2_train_v1"
    / "20261229_013605_952720"
)
AUDIT = (
    ROOT / "results/u10a2_audit_v1"
    / "20261229_013605_952517"
)
DOC = ROOT / "experiments/representation/protocols/U10A34.md"
SEED = 20261229
DRAWS = 5000
CHUNK = 32
DUALS = ("dual_original", "dual_selective", "dual_all")
METRICS = ("AUROC", "AP")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric(y, score, w):
    """Weighted ranking metrics with exact score-tie groups."""
    order = np.argsort(-score, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(score[order])), len(y)-1]
    z = w[:, order]

    n = np.cumsum(z, axis=1)[:, end]
    p = np.cumsum(z*y[order], axis=1)[:, end]
    f = n-p

    dp = np.diff(p, axis=1, prepend=0.)
    df = np.diff(f, axis=1, prepend=0.)
    P, N = p[:, -1], f[:, -1]

    if np.any((P <= 0) | (N <= 0)):
        raise ValueError("Undefined endpoint in resample")

    auc = ((p-.5*dp)*df).sum(1)/(P*N)
    ap = (dp*p/np.where(n > 0, n, 1)).sum(1)/P

    return np.column_stack([auc, ap])


def tests():
    rng = np.random.default_rng(SEED)

    for _ in range(100):
        y = rng.integers(2, size=75)
        s = rng.integers(10, size=75)
        w = rng.integers(4, size=(3, 75))

        for r, m in zip(w, metric(y, s, w)):
            expected = [
                roc_auc_score(y, s, sample_weight=r),
                average_precision_score(y, s, sample_weight=r),
            ]
            np.testing.assert_allclose(
                m, expected, atol=1e-12, rtol=1e-12
            )

    print("PASS | 300 weighted metric checks including ties")



def verify_statement_codes(path, archive, codes):
    """Verify canonical ordering without deserializing object arrays."""
    import io
    import zipfile

    canonical = np.asarray(
        [str(c) for c in codes], dtype=np.str_
    )

    require(canonical.shape == (71,), "Vocabulary dimensions")
    require(len(set(canonical)) == 71, "Duplicate vocabulary")

    try:
        archived = archive["codes"]
    except ValueError as exc:
        if "Object arrays cannot be loaded" not in str(exc):
            raise

        # Serialize only independently known canonical strings.
        # Never deserialize the archived object-array payload.
        expected = io.BytesIO()
        np.save(
            expected,
            np.asarray(canonical.tolist(), dtype=object),
            allow_pickle=True,
        )

        with zipfile.ZipFile(path) as z:
            require(
                z.namelist().count("codes.npy") == 1,
                "Missing or duplicate codes.npy",
            )
            require(
                z.read("codes.npy") == expected.getvalue(),
                f"Canonical vocabulary byte mismatch in {path}",
            )
    else:
        require(
            archived.dtype.kind in ("U", "S"),
            "Unexpected vocabulary dtype",
        )
        np.testing.assert_array_equal(
            archived.astype(str), canonical
        )


def load():
    d = a.load_data(False)
    idx = d["dev"]
    ids = d["ids"][idx]
    patients = d["patient"][idx]
    y = d["y"][idx].astype(np.float64)
    codes = np.asarray(d["codes"], dtype=np.str_)
    recovered = d["recovered"][idx]

    require(len(ids) == 2173, "Development size")
    require(recovered.sum() == 44, "Recovery count")

    scores = {}

    for arm in a.ARMS:
        path = RUN / f"{arm}_development.npz"

        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ecg_id"], ids)
            np.testing.assert_array_equal(z["patient_id"], patients)
            np.testing.assert_array_equal(z["target"], y)
            verify_statement_codes(path, z, codes)

            scores[arm] = z["logits"].astype(np.float64)

        require(scores[arm].shape == y.shape, arm)
        require(np.isfinite(scores[arm]).all(), arm)

    original = pd.read_csv(
        RUN / "statement_metrics.csv",
        keep_default_na=False,
    )

    require(len(original) == 355, "Original statement rows")
    require(
        not original.duplicated(["arm", "code"]).any(),
        "Duplicate original results",
    )

    unit = np.ones((1, len(ids)))

    for arm in a.ARMS:
        ref = (
            original[original.arm == arm]
            .set_index("code")
            .loc[codes]
        )

        values = np.array([
            metric(y[:, j], scores[arm][:, j], unit)[0]
            for j in range(len(codes))
        ])

        np.testing.assert_allclose(
            values,
            ref[list(METRICS)].to_numpy(dtype=float),
            atol=1e-9,
            rtol=1e-9,
        )

    support = pd.read_csv(
        AUDIT / "support.csv",
        keep_default_na=False,
    )
    support = (
        support[support.split == "development"]
        .set_index("code")
        .loc[codes]
    )

    pos = np.array([
        len(np.unique(patients[y[:, j] == 1]))
        for j in range(len(codes))
    ])
    neg = np.array([
        len(np.unique(patients[y[:, j] == 0]))
        for j in range(len(codes))
    ])

    np.testing.assert_array_equal(pos, support.patients.to_numpy())
    np.testing.assert_array_equal(
        y[recovered].sum(0),
        support.recovered_positive.to_numpy(),
    )

    require((pos < 20).sum() == 36, "Sparse statement count")

    print("PASS | All 355 original statement metrics reproduced")
    print("PASS | Patient, target, prediction and recovery alignment")
    print("Development patients:", len(np.unique(patients)))

    return (
        y, patients, codes, recovered, scores,
        d["groups"], pos, neg,
    )


def paired(out):
    tests()
    y, patients, codes, recovered, scores, groups, pos, neg = load()

    eligible = (pos >= 20) & (neg >= 20)
    index = np.flatnonzero(eligible)
    models = ("morphology",) + DUALS

    group_names = list(groups)
    memberships = np.array(
        [groups[g][index] for g in group_names],
        dtype=float,
    )
    sizes = memberships.sum(1)

    require((sizes > 0).all(), "Empty group")
    memberships /= sizes[:, None]

    support = pd.DataFrame({
        "code": codes,
        "positive_patients": pos,
        "negative_patients": neg,
        "included": eligible,
    })
    support.to_csv(out / "inferential_support.csv", index=False)

    print("=== FIXED INFERENTIAL SUPPORT ===")
    for name, size in zip(group_names, sizes):
        print(name, int(size))

    print("Excluded sparse statements:")
    print(", ".join(codes[~eligible]))

    def calculate(w):
        block = np.empty(
            (len(w), len(models), len(index), 2),
            dtype=np.float64,
        )

        for k, j in enumerate(index):
            for i, arm in enumerate(models):
                block[:, i, k, :] = metric(
                    y[:, j], scores[arm][:, j], w
                )

        macro = np.einsum(
            "bmjk,gj->bmgk", block, memberships
        )

        return macro

    baseline = calculate(np.ones((1, len(y))))[0]
    original = baseline[1:] - baseline[0]

    unique, inverse = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(SEED)
    boot = np.empty((DRAWS,) + original.shape)
    start = time.monotonic()

    for first in range(0, DRAWS, CHUNK):
        n = min(CHUNK, DRAWS - first)

        # A single patient resample is shared across every endpoint.
        sampled = rng.integers(
            len(unique), size=(n, len(unique))
        )

        counts = np.stack([
            np.bincount(row, minlength=len(unique))
            for row in sampled
        ])

        w = counts[:, inverse].astype(np.float64)
        values = calculate(w)

        boot[first:first+n] = values[:, 1:] - values[:, :1]

        done = first + n
        if first == 0 or done % 320 == 0 or done == DRAWS:
            elapsed = time.monotonic() - start
            eta = elapsed / done * (DRAWS - done)
            print(
                f"Bootstrap {done}/{DRAWS} | "
                f"ETA {eta/60:.1f} min",
                flush=True,
            )

    require(np.isfinite(boot).all(), "Nonfinite bootstrap")

    se = boot.std(axis=0, ddof=1)
    require((se > 0).all(), "Degenerate contrast")

    maximum = np.max(
        np.abs((boot-original)/se).reshape(DRAWS, -1),
        axis=1,
    )
    critical = np.quantile(maximum, .95, method="higher")

    lower = original - critical*se
    upper = original + critical*se

    rows = []

    for i, arm in enumerate(DUALS):
        for j, group in enumerate(group_names):
            for k, name in enumerate(METRICS):
                lo = lower[i, j, k]
                hi = upper[i, j, k]

                rows.append(dict(
                    arm=arm,
                    reference="morphology",
                    group=group,
                    statements=int(sizes[j]),
                    metric=name,
                    reference_value=baseline[0, j, k],
                    candidate_value=baseline[i+1, j, k],
                    difference=original[i, j, k],
                    adjusted_lower=lo,
                    adjusted_upper=hi,
                    direction=(
                        "higher" if lo > 0
                        else "lower" if hi < 0
                        else "unclear"
                    ),
                ))

    result = pd.DataFrame(rows)
    result.to_csv(out / "paired.csv", index=False)

    np.savez_compressed(
        out / "bootstrap.npz",
        draws=boot,
        point=original,
        critical=critical,
        arms=np.array(DUALS),
        groups=np.array(group_names),
        metrics=np.array(METRICS),
        codes=codes[index],
    )

    print("\n=== U10-A3 | PAIRED PATIENT INTERVALS ===")
    print("Simultaneous critical value:", critical)
    print(result.round(6).to_string(index=False))
    print("PASS | 24 jointly adjusted comparisons")
    print("PASS | Fixed statement sets and paired patient draws")


def recovery(out):
    tests()
    y, patients, codes, recovered, scores, groups, pos, neg = load()

    # This control is constructed after inspection of U10-A2.
    # It is exploratory and cannot establish generalization.
    diagnostic = groups["diagnostic"]

    scores["category_route"] = np.where(
        diagnostic[None, :],
        scores["morphology"],
        scores["dual_original"],
    )

    rows = []
    strata = {
        "all": np.ones(len(y), dtype=bool),
        "historical": ~recovered,
        "recovered": recovered,
    }

    for j, code in enumerate(codes):
        for name, keep in strata.items():
            target = y[keep, j]
            p = int(target.sum())
            n = len(target) - p

            arms = {
                arm: score[keep, j]
                for arm, score in scores.items()
            }

            if name == "all":
                arms["recovery_indicator"] = recovered.astype(float)

            for arm, score in arms.items():
                auc, ap = np.nan, np.nan

                if p and n:
                    auc, ap = metric(
                        target, score, np.ones((1, len(target)))
                    )[0]

                rows.append(dict(
                    code=code,
                    stratum=name,
                    arm=arm,
                    positive=p,
                    negative=n,
                    positive_patients=len(
                        np.unique(patients[keep][target == 1])
                    ),
                    AUROC=auc,
                    AP=ap,
                ))

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "stratified.csv", index=False)

    all_rows = frame[frame.stratum == "all"]
    focus = ["PACE", "AFLT", "AFIB", "PSVT", "BIGU", "PVC"]

    print("\n=== RECOVERY INDICATOR BASELINE ===")
    print(
        all_rows[
            (all_rows.arm == "recovery_indicator")
            & all_rows.code.isin(focus)
        ].round(6).to_string(index=False)
    )

    print("\n=== WITHIN-RECOVERY PERFORMANCE ===")

    subset = frame[
        (frame.stratum == "recovered")
        & frame.code.isin(focus)
        & frame.arm.isin(["morphology", "timing", "dual_original"])
    ]
    print(subset.round(6).to_string(index=False))

    print("\n=== HISTORICAL-ONLY PERFORMANCE ===")

    subset = frame[
        (frame.stratum == "historical")
        & frame.code.isin(focus)
        & frame.arm.isin(["morphology", "timing", "dual_original"])
    ]
    print(subset.round(6).to_string(index=False))

    summary = []

    for metric_name in METRICS:
        pivot = all_rows.pivot(
            index="code", columns="arm", values=metric_name
        ).loc[codes]

        oracle = pivot[list(a.ARMS)].max(axis=1)

        for group, membership in groups.items():
            for arm in list(a.ARMS) + ["category_route"]:
                summary.append(dict(
                    metric=metric_name,
                    group=group,
                    arm=arm,
                    value=pivot.loc[membership, arm].mean(),
                ))

            summary.append(dict(
                metric=metric_name,
                group=group,
                arm="optimistic_oracle",
                value=oracle.loc[membership].mean(),
            ))

        changes = pd.DataFrame({
            "code": codes,
            "patients": pos,
            "diagnostic": diagnostic,
            "rhythm": groups["rhythm"],
            "form": groups["form"],
            "morphology": pivot["morphology"].to_numpy(),
            "dual_original": pivot["dual_original"].to_numpy(),
        })

        changes["difference"] = (
            changes.dual_original - changes.morphology
        )

        changes.to_csv(
            out / f"statement_changes_{metric_name}.csv",
            index=False,
        )

        stable = changes[(pos >= 20) & (neg >= 20)]

        print(f"\n=== LARGEST SUPPORTED GAINS | {metric_name} ===")
        print(
            stable.nlargest(10, "difference")
            .round(6).to_string(index=False)
        )

        print(f"\n=== LARGEST SUPPORTED LOSSES | {metric_name} ===")
        print(
            stable.nsmallest(10, "difference")
            .round(6).to_string(index=False)
        )

    report = pd.DataFrame(summary)
    report.to_csv(out / "routing.csv", index=False)

    routed = report[report.arm == "category_route"]
    morph = report[report.arm == "morphology"]

    np.testing.assert_allclose(
        routed.loc[routed.group == "diagnostic", "value"],
        morph.loc[morph.group == "diagnostic", "value"],
    )

    print("\n=== U10-A4 | MODALITY COMPLEMENTARITY ===")
    print(
        report.pivot(
            index=["metric", "group"],
            columns="arm",
            values="value",
        ).round(6).to_string()
    )

    print("PASS | Diagnostic routing identity")
    print("PASS | Undefined strata retained")
    print("PASS | No training or threshold selection")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True,
        choices=["check", "paired", "recovery"],
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.stage == "check":
        tests()
        load()
        return

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
        if args.stage == "paired":
            paired(args.out)
        else:
            recovery(args.out)
        print("PASS | Fold-8 development only")
        print("DONE |", args.out)
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    experiment = (
        "u10a3_paired_v1"
        if args.stage == "paired"
        else "u10a4_recovery_v1"
    )
    out = ROOT / "results" / experiment / stamp

    print("RUN:", out, flush=True)

    inputs = [
        *a.inputs(),
        RUN / "statement_metrics.csv",
        AUDIT / "support.csv",
        DOC,
        ROOT / "experiments/representation/protocols/U10A2-results.md",
        *[RUN / f"{arm}_development.npz" for arm in a.ARMS],
    ]

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u10a34_analysis",
            "--stage", args.stage,
            "--out", str(out),
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance" / experiment,
        seeds=[SEED],
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
