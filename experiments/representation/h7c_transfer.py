"""H7-C. Transfer locked fold 8 thresholds to fold 9."""

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from experiments.representation import (
    h7a_probe as a,
    h7b_shared_budget as b,
)

from experiments.representation.h6_hyp import SSL
from reproducibility.provenance import run


u = a.u
SEED = 271231


def labels(ids, pid, y, e):
    """Reproduce the original H7-A subtype definition."""
    d = pd.read_csv(
        a.A,
        keep_default_na=False,
        usecols=[
            "ecg_id",
            "patient_id",
            "positive_hyp_codes",
            "strat_fold",
        ],
    ).set_index("ecg_id")

    assert d.index.is_unique

    d = d.loc[ids]

    np.testing.assert_array_equal(
        d.patient_id, pid
    )

    c = d.positive_hyp_codes

    np.testing.assert_array_equal(
        c.ne(""),
        e[:, 1] & (y[:, 1] == 1),
    )

    lvh = np.array([
        "LVH" in v.split("|")
        for v in c
    ])

    target = np.where(
        c.ne(""),
        np.where(lvh, 1, 2),
        0,
    )

    return target, d.strat_fold.to_numpy()


def calls(x, z, cuts):
    """Apply frozen and shared-budget decisions."""
    return (
        x >= cuts[0],
        (x >= cuts[1]) | (z >= cuts[2]),
    )


def stats(pid, t, old, new, out):
    """Patient-clustered paired bootstrap with fixed cutoffs."""
    _, ix = np.unique(
        pid, return_inverse=True
    )

    n = ix.max()+1

    rng = np.random.default_rng(SEED)

    rows = []
    cols = []

    for name, mask in [
        ("overall", t > 0),
        ("LVH", t == 1),
        ("other", t == 2),
        ("specificity", t == 0),
    ]:
        x, y = (
            (old, new)
            if name != "specificity"
            else (~old, ~new)
        )

        gain = mask & ~x & y
        loss = mask & x & ~y

        rows.append([
            name,
            mask.sum(),
            x[mask].sum(),
            y[mask].sum(),
            gain.sum(),
            loss.sum(),
        ])

        cols.extend([
            np.bincount(
                ix[m],
                minlength=n,
            )
            for m in (mask, gain, loss)
        ])

    counts = np.stack(cols, axis=1)

    def delta(v):
        return (
            v[..., 1::3] - v[..., 2::3]
        ) / v[..., ::3]

    point = delta(counts.sum(0))

    draws = []

    for _ in range(100):
        w = rng.multinomial(
            n, np.full(n, 1/n),
            size=100,
        )

        draws.append(
            delta(w @ counts)
        )

    draws = np.vstack(draws)

    assert np.isfinite(draws).all()
    assert draws.shape == (10000, 4)

    lo, hi = np.quantile(
        draws,
        [.05/8, 1-.05/8],
        axis=0,
    )

    r = pd.DataFrame(
        rows,
        columns=(
            "metric n frozen candidate gained lost"
        ).split(),
    )

    r["delta_pp"] = 100*point
    r["low_pp"] = 100*lo
    r["high_pp"] = 100*hi

    print(r.round(3).to_string(index=False))

    print(
        "False positives:",
        old[t == 0].sum(),
        "->",
        new[t == 0].sum(),
    )

    spec = (~new[t == 0]).mean()

    print(
        "Achieved specificity:",
        round(spec, 6),
    )

    passes = (
        spec >= .98
        and lo[0] > 0
        and lo[2] > 0
        and point[1] >= 0
    )

    print(
        "ADVANCE TO FURTHER TESTING:",
        bool(passes),
    )

    r.to_csv(
        out/"paired.csv",
        index=False,
    )

    np.savez_compressed(
        out/"draws.npz",
        deltas=draws,
    )


def worker(out):
    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("=== H7-C | LOCKED THRESHOLD TRANSFER ===")
    print("Device:", u.DEVICE)
    print("Seeds:", a.SEEDS)

    ids, pid, y, e, off, tr, va, _ = (
        u.ua3.cohort()
    )

    t, fold = labels(ids, pid, y, e)

    assert np.all(fold[tr] <= 7)
    assert np.all(fold[va] == 8)

    train = tr[e[tr, 1]]
    keep = e[va, 1]

    np.testing.assert_array_equal(
        np.bincount(t[train]),
        [13091, 1495, 356],
    )

    with np.load(
        b.SOURCE, allow_pickle=False
    ) as z:
        for k, v in [
            ("ecg_id", ids[va][keep]),
            ("patient_id", pid[va][keep]),
            ("target", t[va][keep]),
            ("seeds", a.SEEDS),
        ]:
            np.testing.assert_array_equal(
                z[k], v
            )

        f = z["frozen"]
        s = z["lead_other_only"]

    v = t[va][keep]
    neg = v == 0

    x = f.mean(0).astype(float)
    z = s.mean(0).astype(float)

    cuts = [
        b.threshold(x[neg], 37),
        b.threshold(x[neg], 27),
        b.threshold(z[neg], 10),
    ]

    old, new = calls(x, z, cuts)

    for pred, expected in [
        (old, [37, 136, 2]),
        (new, [37, 131, 14]),
    ]:
        np.testing.assert_array_equal(
            np.bincount(
                v[pred], minlength=3
            ),
            expected,
        )

    np.savez(
        out/"locked.npz",
        cuts=cuts,
        seeds=a.SEEDS,
    )

    print("PASS | Original H7-B counts reproduced")

    print(
        "LOCKED | baseline / original branch / specialist",
        cuts,
    )

    data = np.load(
        u.SOURCE,
        mmap_mode="r",
        allow_pickle=False,
    )

    probes = []

    # Refit using the original H7-A training specification.
    for i, seed in enumerate(a.SEEDS):
        model = u.u2.load_frozen(seed).eval()

        dev = a.extract(
            model, data, off, va
        )[keep]

        np.testing.assert_allclose(
            dev[:, 1],
            f[i],
            atol=2e-6,
            rtol=2e-6,
        )

        fit = a.extract(
            model, data, off, train
        )[:, 53:]

        scaler = a.StandardScaler().fit(fit)

        head = a.LogisticRegression(
            C=.01,
            max_iter=2000,
            tol=1e-6,
        ).fit(
            scaler.transform(fit),
            t[train],
        )

        assert head.n_iter_.max() < 2000

        p = head.predict_proba(
            scaler.transform(dev[:, 53:])
        )[:, 2]

        np.testing.assert_allclose(
            p, s[i],
            atol=2e-6,
            rtol=2e-6,
        )

        probes.append((scaler, head))

        np.savez(
            out/f"probe_{seed}.npz",
            mean=scaler.mean_,
            scale=scaler.scale_,
            coef=head.coef_,
            intercept=head.intercept_,
            classes=head.classes_,
        )

        print(
            "PASS | Fold 8 specialist reproduction",
            seed,
            flush=True,
        )

        del model, fit

    del data

    print("PASS | All specialist weights finalized")

    # Open fold 9 only after specialist verification.
    with np.load(
        SSL, allow_pickle=False
    ) as ref:
        i9, p9, y9, e9 = (
            ref[k] for k in (
                "ecg_id",
                "patient_id",
                "actual",
                "eligible",
            )
        )

        frozen = ref["seed_probabilities"]

        np.testing.assert_array_equal(
            ref["classes"], u.g.CLASSES
        )

        np.testing.assert_array_equal(
            ref["seeds"], a.SEEDS
        )

        base = ref["probabilities"][
            :, 1
        ].astype(float)

        np.testing.assert_allclose(
            frozen.mean(0)[:, 1],
            base,
            atol=1e-7,
        )

    assert len(np.unique(i9)) == len(i9) == 2146
    assert len(np.unique(p9)) == 1917

    assert not np.intersect1d(
        pid, p9
    ).size

    t9, fold = labels(
        i9, p9, y9, e9
    )

    assert np.all(fold == 9)

    k = e9[:, 1]

    np.testing.assert_array_equal(
        np.bincount(t9[k]),
        [1877, 210, 58],
    )

    with np.load(
        u.ua3.CACHE,
        allow_pickle=False,
    ) as cache:
        lengths = dict(zip(
            cache["ecg_id"],
            np.diff(cache["offsets"]),
        ))

    offsets = np.r_[
        0,
        np.cumsum(
            [lengths[j] for j in i9],
            dtype=np.int64,
        ),
    ]

    assert offsets[-1] == 24292

    data, _, _ = u.ua3.extract_development(
        out/"original_40.npy",
        i9,
        offsets,
    )

    probs = []

    for i, (scaler, head) in enumerate(probes):
        model = u.u2.load_frozen(
            a.SEEDS[i]
        ).eval()

        x9 = a.extract(
            model,
            data,
            offsets,
            np.arange(len(i9)),
        )

        np.testing.assert_allclose(
            x9[:, :5],
            frozen[i],
            atol=2e-6,
            rtol=2e-6,
        )

        probs.append(
            head.predict_proba(
                scaler.transform(x9[:, 53:])
            )[:, 2]
        )

        print(
            "PASS | Fold 9 frozen reproduction",
            a.SEEDS[i],
            flush=True,
        )

        del model

    old, new = calls(
        base,
        np.mean(probs, 0),
        cuts,
    )

    np.testing.assert_array_equal(
        np.bincount(
            t9[k & old], minlength=3
        ),
        [39, 125, 1],
    )

    np.savez_compressed(
        out/"predictions.npz",
        ecg_id=i9,
        patient_id=p9,
        eligible=k,
        target=t9,
        base=base,
        specialists=probs,
        old=old,
        new=new,
    )

    print("=== H7-C | LOCKED FOLD 9 TRANSFER ===")

    stats(
        p9[k],
        t9[k],
        old[k],
        new[k],
        out,
    )

    print("PASS | 10,000 paired patient resamples")
    print("PASS | Original Transformer weights unchanged")
    print("PASS | No fold 10 or external evaluation")
    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(Path(sys.argv[1]))

    else:
        out = Path("results/hypertrophy_transfer")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Results already exist: {out}")

        files = [
            a.A,
            b.SOURCE,
            u.COHORT,
            u.SOURCE,
            u.ua3.CACHE,
            SSL,
            Path("experiments/representation/protocols/H7C.md"),
            *[
                u.u2.SOURCE/f"C_ssl_seed{s}.pt"
                for s in a.SEEDS
            ],
        ]

        rec = run(
            Path.cwd(),
            [
                sys.executable,
                "-B", "-u",
                "-m", __spec__.name,
                str(out),
            ],
            files,
            [out],
            "results/_provenance",
            seeds=[*a.SEEDS, SEED],
        )

        if rec["status"] != "completed":
            raise SystemExit(1)
