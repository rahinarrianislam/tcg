"""H7-B. Evaluate shared false-positive budgets for HYP."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)

from sklearn.model_selection import StratifiedGroupKFold

from reproducibility.provenance import run


ROOT = Path("results/h7b_shared_budget_v1")

SOURCE = Path(
    'results/hypertrophy_representation_probe/fold8.npz'
)

DOC = Path("experiments/representation/protocols/H7B.md")

SEED = 271230

ALLOCATIONS = {
    "90_10": .90,
    "75_25": .75,
    "50_50": .50,
}


def threshold(scores, budget):
    """Select the lowest conservative threshold under an FP cap."""
    s = np.sort(
        np.asarray(scores, dtype=float)
    )[::-1]

    assert len(s)
    assert np.isfinite(s).all()
    assert budget >= 0

    if budget >= len(s):
        return -np.inf

    return np.nextafter(
        s[budget], np.inf
    )


def decisions(base, specialist, composite, neg, pct):
    """Calculate fixed decisions using calibration negatives."""
    budget = int(neg.sum())*(100-pct)//100

    a = threshold(base[neg], budget)
    b = threshold(specialist[neg], budget)
    c = threshold(composite[neg], budget)

    result = {
        "frozen": base >= a,
        "lead_split": composite >= c,
        "specialist": specialist >= b,
        "unrestricted": (base >= a) | (specialist >= b),
    }

    for name, fraction in ALLOCATIONS.items():
        first = int(budget*fraction)
        second = budget-first

        t1 = threshold(base[neg], first)
        t2 = threshold(specialist[neg], second)

        result[name] = (
            (base >= t1)
            | (specialist >= t2)
        )

        assert (
            result[name] & neg
        ).sum() <= budget

    return result


def summarize(target, calls, reference, name, pct):
    neg = target == 0
    lvh = target == 1
    other = target == 2

    pos = ~neg

    fp = int((calls & neg).sum())

    lvh_tp = int((calls & lvh).sum())
    other_tp = int((calls & other).sum())

    return {
        "target": pct,
        "strategy": name,
        "FP": fp,
        "TP": lvh_tp + other_tp,
        "LVH_TP": lvh_tp,
        "other_TP": other_tp,
        "specificity": 1-fp/neg.sum(),
        "sensitivity": calls[pos].mean(),
        "LVH_sens": calls[lvh].mean(),
        "other_sens": calls[other].mean(),
        "gained": int((calls & ~reference & pos).sum()),
        "lost": int((~calls & reference & pos).sum()),
        "LVH_lost": int((~calls & reference & lvh).sum()),
        "other_gained": int((calls & ~reference & other).sum()),
    }


def frontier(target, base, specialist, pct):
    """Explore the attainable two-threshold trade-off."""
    neg = target == 0
    budget = int(neg.sum())*(100-pct)//100

    reference = base >= threshold(
        base[neg], budget
    )

    rows = []

    for first in range(budget+1):
        t1 = threshold(base[neg], first)
        first_calls = base >= t1

        used = int((first_calls & neg).sum())

        remaining = neg & ~first_calls

        t2 = threshold(
            specialist[remaining],
            budget-used,
        )

        calls = (
            first_calls
            | (specialist >= t2)
        )

        assert (calls & neg).sum() <= budget

        row = summarize(
            target, calls,
            reference, f"budget_{first}", pct,
        )

        row.update(
            base_budget=first,
            base_threshold=t1,
            specialist_threshold=t2,
        )

        rows.append(row)

    return pd.DataFrame(rows)


def verify_thresholds():
    rng = np.random.default_rng(SEED)

    for n in (10, 49, 50, 101, 1861):
        for scores in (
            rng.random(n),
            rng.integers(0, 10, n).astype(float),
        ):
            for budget in range(min(n, 40)):
                t = threshold(scores, budget)

                assert (scores >= t).sum() <= budget

                if budget < n:
                    assert (
                        scores >= np.nextafter(t, -np.inf)
                    ).sum() > budget

    print("PASS | Conservative thresholds and tied scores")


def worker(out):
    out.mkdir(parents=True, exist_ok=False)

    verify_thresholds()

    with np.load(SOURCE, allow_pickle=False) as z:
        ids = z["ecg_id"]
        pid = z["patient_id"]
        target = z["target"].astype(int)

        np.testing.assert_array_equal(
            z["seeds"], np.arange(42, 47)
        )

        probabilities = {}

        for name in (
            "frozen",
            "lead_split",
            "lead_other_only",
        ):
            p = z[name]

            assert p.shape == (5, 2129)
            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()

            probabilities[name] = p.mean(0).astype(float)

    assert len(ids) == len(np.unique(ids)) == 2129
    assert np.isfinite(pid).all()

    np.testing.assert_array_equal(
        np.bincount(target),
        [1861, 213, 55],
    )

    base = probabilities["frozen"]
    specialist = probabilities["lead_other_only"]
    composite = probabilities["lead_split"]

    assert (specialist <= composite + 1e-7).all()

    neg = target == 0
    lvh = target == 1
    other = target == 2

    keep = neg | other

    for scores, expected in [
        (base, [.81429, .08194]),
        (specialist, [.88851, .30285]),
        (composite, [.84450, .11067]),
    ]:
        actual = [
            roc_auc_score(other[keep], scores[keep]),
            average_precision_score(other[keep], scores[keep]),
        ]

        np.testing.assert_allclose(
            actual, expected,
            atol=6e-6, rtol=0,
        )

    print("PASS | H7-A non-LVH ranking scores reproduced")

    fixed_rows = []
    cross_rows = []
    all_frontiers = []
    saved = {}

    for pct in (95, 98):
        budget = int(neg.sum())*(100-pct)//100

        predicted = decisions(
            base, specialist, composite, neg, pct
        )

        reference = predicted["frozen"]

        # Confirm the FP-budget procedure against ROC estimates.
        for scores, name in [
            (base, "frozen"),
            (specialist, "specialist"),
            (composite, "lead_split"),
        ]:
            fpr, tpr, _ = roc_curve(
                other[keep],
                scores[keep],
                drop_intermediate=False,
            )

            matched = tpr[
                fpr <= (100-pct)/100
            ].max()

            np.testing.assert_allclose(
                predicted[name][other].mean(),
                matched,
            )

        if pct == 98:
            assert (reference & lvh).sum() == 136
            assert (reference & other).sum() == 2

            assert (
                predicted["specialist"] & other
            ).sum() == 18

        print(f"\n=== MATCHED {pct}% | FP BUDGET {budget} ===")

        for name, calls in predicted.items():
            fixed_rows.append(
                summarize(
                    target, calls, reference,
                    name, pct,
                )
            )

        table = pd.DataFrame(fixed_rows)

        print(
            table[table.target == pct][[
                "strategy", "FP", "TP",
                "LVH_TP", "other_TP",
                "specificity", "sensitivity",
                "gained", "lost",
            ]].round(5).to_string(index=False)
        )

        # Fit thresholds without using the scored patients.
        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=SEED,
        )

        cross = {
            name: np.zeros(len(ids), dtype=bool)
            for name in predicted
        }

        seen = np.zeros(len(ids), dtype=int)

        for train, test in splitter.split(
            ids, target, groups=pid
        ):
            assert not np.intersect1d(
                pid[train], pid[test]
            ).size

            train_neg = np.zeros(len(ids), dtype=bool)
            train_neg[train] = neg[train]

            calls = decisions(
                base, specialist,
                composite, train_neg, pct,
            )

            for name, value in calls.items():
                cross[name][test] = value[test]

            seen[test] += 1

        assert (seen == 1).all()

        print(f"\n=== CROSS-FITTED {pct}% TARGET ===")

        for name, calls in cross.items():
            cross_rows.append(
                summarize(
                    target,
                    calls,
                    cross["frozen"],
                    name,
                    pct,
                )
            )

            saved[f"p{pct}_{name}"] = calls

        table = pd.DataFrame(cross_rows)

        print(
            table[table.target == pct][[
                "strategy", "FP", "TP",
                "LVH_TP", "other_TP",
                "specificity", "sensitivity",
                "gained", "lost",
            ]].round(5).to_string(index=False)
        )

        f = frontier(
            target, base, specialist, pct
        )

        all_frontiers.append(f)

        best = f.sort_values(
            ["TP", "LVH_TP", "FP"],
            ascending=[False, False, True],
        ).iloc[0]

        preserve = f[
            f.LVH_TP >= (reference & lvh).sum()
        ]

        print(
            f"\n=== EXPLORATORY FRONTIER {pct}% ==="
        )

        print("Original TP:", int(
            (reference & ~neg).sum()
        ))

        print("Maximum combined TP:", int(best.TP))
        print("LVH TP at maximum:", int(best.LVH_TP))
        print("Other TP at maximum:", int(best.other_TP))
        print("False positives:", int(best.FP))

        if len(preserve):
            print(
                "Maximum other TP preserving LVH count:",
                int(preserve.other_TP.max()),
            )

    pd.DataFrame(fixed_rows).to_csv(
        out/"matched.csv", index=False
    )

    pd.DataFrame(cross_rows).to_csv(
        out/"cross_fitted.csv", index=False
    )

    pd.concat(
        all_frontiers, ignore_index=True
    ).to_csv(
        out/"exploratory_frontier.csv",
        index=False,
    )

    np.savez_compressed(
        out/"cross_fitted_decisions.npz",
        ecg_id=ids,
        patient_id=pid,
        target=target,
        **saved,
    )

    print("\nPASS | Patient-separated threshold estimation")
    print("PASS | No training or original model changes")
    print("PASS | No fold 9/10 or Georgia evaluation")
    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(Path(sys.argv[1]))

    else:
        out = Path("results/hypertrophy_shared_budget")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Results already exist: {out}")

        result = run(
            Path.cwd(),
            [
                sys.executable,
                "-B", "-u",
                "-m", __spec__.name,
                str(out),
            ],
            [SOURCE, DOC],
            [out],
            "results/_provenance",
            seeds=[SEED],
        )

        if result["status"] != "completed":
            raise SystemExit(1)
