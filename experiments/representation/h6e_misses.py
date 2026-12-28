"""H6-E. Reconcile locked HYP errors by positive code combination."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.representation.h6_hyp import (
    ARMS,
    CLASSES,
    groups,
)


def main(root, audit, out):

    with np.load(
        root/"all12_head.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(
            z["arms"], ARMS
        )

        cuts = dict(zip(
            ARMS, z["thresholds"]
        ))

    with np.load(
        root/"all12_predictions.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(
            z["classes"], CLASSES
        )

        ids, pid, y, e = (
            z[k] for k in (
                "ecg_id",
                "patient_id",
                "actual",
                "eligible",
            )
        )

        hit = {
            k: z[k][:, 1].astype(float) >= cuts[k]
            for k in ARMS
        }

    assert len(np.unique(ids)) == len(ids) == 2146

    # Restrict analysis to the established fold 9 cohort.
    a = pd.read_csv(
        audit,
        keep_default_na=False,
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
            "positive_hyp_codes",
        ],
    ).set_index("ecg_id")
    assert a.index.is_unique
    a = a.loc[ids]

    np.testing.assert_array_equal(
        a.patient_id, pid
    )

    assert a.strat_fold.eq(9).all()

    pos = e[:, 1] & (y[:, 1] == 1)

    np.testing.assert_array_equal(
        a.positive_hyp_codes.ne(""),
        pos,
    )

    masks = groups(y, e)

    b, p, c = (
        hit[k] for k in ARMS
    )

    ref = pd.read_csv(
        root/"summary.csv"
    )

    ref = ref[
        ref["view"] == "all12"
    ].set_index(["arm", "group"])

    # Independently reproduce the locked H6 confusion counts.
    for k, h in hit.items():
        for name, mask in masks.items():
            observed = [
                (mask & pos & h).sum(),
                (mask & ~pos & h).sum(),
                (mask & pos & ~b & h).sum(),
                (mask & pos & b & ~h).sum(),
            ]

            np.testing.assert_array_equal(
                observed,
                ref.loc[
                    (k, name),
                    ["TP", "FP", "gained", "lost"],
                ].to_numpy(dtype=int),
            )

    print(
        "PASS | Reproduced all 12 H6 rows "
        "at original cutoffs"
    )

    # Separate isolated positives before assigning other strata.
    strata = np.select(
        [
            masks["isolated"],
            masks["absent"],
            masks["present"],
        ],
        [
            "isolated",
            "other_absent",
            "present",
        ],
        default="masked",
    )

    t = pd.DataFrame(dict(
        group=strata,
        codes=a.positive_hyp_codes.to_numpy(),
        n=1,
        missed=~b,
        pooled_gain=~b & p,
        pooled_loss=b & ~p,
        cond_gain=~b & c,
        cond_loss=b & ~c,
        missed_by_all=~b & ~p & ~c,
    ))

    r = (
        t.loc[pos]
        .groupby(["group", "codes"])
        .sum()
        .reset_index()
    )

    r["miss_pct"] = (
        100*r.missed/r.n
    ).round(1)

    r = r.sort_values(
        ["group", "missed"],
        ascending=[True, False],
    )

    assert r.n.sum() == 268

    absent = r[
        r.group.isin([
            "isolated",
            "other_absent",
        ])
    ]

    assert tuple(
        absent[[
            "n",
            "missed",
            "cond_gain",
            "cond_loss",
        ]].sum()
    ) == (136, 98, 0, 4)

    assert absent.missed_by_all.sum() == 97

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    r.to_csv(
        out/"code_combinations.csv",
        index=False,
    )

    print(
        "=== H6-E | FROZEN MISSES "
        "AND PAIRED CHANGES ==="
    )

    print(r.to_string(index=False))

    print("DONE |", out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
