"""H7-A. Probe frozen HYP-query and pre-query lead representations."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

from reproducibility.provenance import run
from experiments.representation import (
    u3_cross_lead_distillation as u
)


R = Path("results")

A = R / (
    "diagnostic_label_audit/"
    "recording_label_audit.csv"
)

REF = R / (
    'cross_lead_confirmation/train/fold8_predictions.npz'
)

SEEDS = tuple(range(42, 47))


def extract(model, x, off, rows):
    """Capture existing spatial and diagnostic embeddings."""
    import torch

    buf = {}

    def tap(key):
        def hook(module, args, out):
            buf[key] = out.detach()

        return hook

    handles = [
        model.norm.register_forward_hook(
            tap("lead")
        ),
        model.query_norm.register_forward_hook(
            tap("query")
        ),
    ]

    chunks = []

    try:
        with torch.no_grad():
            for ix in u.ssl.batches(
                rows,
                False,
                np.random.default_rng(0),
            ):
                buf.clear()

                z, valid = u.ac.batch_data(
                    x, off, ix
                )

                logits, _ = model(
                    z, valid, u.u2.ALL
                )

                q = buf["query"]
                b = buf["lead"]

                assert q.shape == (len(ix), 5, 48)
                assert b.shape == (len(ix), 12, 48)

                batch = torch.cat([
                    logits.sigmoid(),
                    q[:, 1],
                    b.flatten(1),
                ], dim=1)

                chunks.append(
                    batch.cpu().numpy()
                )

    finally:
        for handle in handles:
            handle.remove()

    a = np.concatenate(chunks)

    assert a.shape == (len(rows), 629)
    assert np.isfinite(a).all()

    return a


def probe(train, dev, target):
    """Fit matched binary and subtype classifiers."""
    scaler = StandardScaler().fit(train)

    x = scaler.transform(train)
    v = scaler.transform(dev)

    scores = {}

    for name, y in [
        ("binary", target > 0),
        ("split", target),
    ]:
        m = LogisticRegression(
            C=.01,
            max_iter=2000,
            tol=1e-6,
        ).fit(x, y)

        assert m.n_iter_.max() < 2000

        p = m.predict_proba(v)

        assert p.shape[1] == (
            2 if name == "binary" else 3
        )

        scores[name] = p[:, 1:].sum(1)

        if name == "split":
            scores["other_only"] = p[:, 2]

    return scores


def report(target, scores):
    """Compare subtype ranking using identical negatives."""
    rows = []

    for name, p in scores.items():
        for group, pos in [
            ("all", target > 0),
            ("LVH", target == 1),
            ("other", target == 2),
        ]:
            if (
                name.endswith("other_only")
                and group != "other"
            ):
                continue

            keep = pos | (target == 0)

            y = pos[keep]
            z = p[keep]

            f, t, _ = roc_curve(
                y, z,
                drop_intermediate=False,
            )

            rows.append([
                group,
                name,
                int(y.sum()),
                roc_auc_score(y, z),
                average_precision_score(y, z),
                t[f <= .05].max(),
                t[f <= .02].max(),
            ])

    return pd.DataFrame(
        rows,
        columns=(
            "group score n AUROC AP sens95 sens98"
        ).split(),
    )


def worker(out):
    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("=== H7-A | FROZEN SUBTYPE PROBES ===")
    print("Device:", u.DEVICE)
    print("Seeds:", SEEDS)

    ids, pid, y, e, off, tr, va, _ = (
        u.ua3.cohort()
    )

    a = pd.read_csv(
        A,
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

    assert a.strat_fold.iloc[tr].between(1, 7).all()
    assert a.strat_fold.iloc[va].eq(8).all()

    codes = a.positive_hyp_codes

    np.testing.assert_array_equal(
        codes.ne(""), y[:, 1] == 1
    )

    lvh = np.array([
        "LVH" in c.split("|")
        for c in codes
    ])

    target = np.where(
        y[:, 1] == 1,
        np.where(lvh, 1, 2),
        0,
    )

    train = tr[e[tr, 1]]
    keep = e[va, 1]
    test = target[va][keep]

    for key, values in [
        ("train", target[train]),
        ("fold8", test),
    ]:
        print(
            key,
            "negative / LVH / other",
            np.bincount(values, minlength=3),
        )

        assert set(values) == {0, 1, 2}

    # Verify every frozen seed against the U3-C archive.
    with np.load(
        REF, allow_pickle=False
    ) as z:
        for k, v in [
            ("ecg_id", ids[va]),
            ("patient_id", pid[va]),
            ("actual", y[va]),
            ("eligible", e[va]),
            ("seeds", SEEDS),
            ("configs", u.NAMES),
            ("classes", u.g.CLASSES),
        ]:
            np.testing.assert_array_equal(
                z[k], v
            )

        j = z["strategies"].tolist().index(
            "frozen"
        )

        ref = z["seed_probabilities"][j, :, 0]

        np.testing.assert_allclose(
            ref.mean(0),
            z["frozen"][0],
            atol=1e-7,
        )

    x = np.load(
        u.SOURCE,
        mmap_mode="r",
        allow_pickle=False,
    )

    assert x.shape == (192709, 12, 40)

    print("PASS | Development and fold 8 alignment")

    runs = []

    for i, seed in enumerate(SEEDS):
        print("EXTRACTING |", seed, flush=True)

        model = u.u2.load_frozen(seed).eval()

        dev = extract(
            model, x, off, va
        )

        np.testing.assert_allclose(
            dev[:, :5],
            ref[i],
            atol=2e-6,
            rtol=2e-6,
        )

        print("PASS | Frozen reproduction", seed)

        fit = extract(
            model, x, off, train
        )

        del model

        scores = {
            "frozen": ref[i, keep, 1].astype(float)
        }

        for key, sl in [
            ("query", slice(5, 53)),
            ("lead", slice(53, None)),
        ]:
            predictions = probe(
                fit[:, sl],
                dev[keep, sl],
                target[train],
            )

            for name, p in predictions.items():
                scores[key+"_"+name] = p

        del fit

        runs.append(scores)

        print(
            "PASS | Four matched probes",
            seed,
            flush=True,
        )

    stacks = {
        k: np.stack([r[k] for r in runs])
        for k in runs[0]
    }

    np.savez_compressed(
        out/"fold8.npz",
        ecg_id=ids[va][keep],
        patient_id=pid[va][keep],
        target=test,
        seeds=SEEDS,
        **stacks,
    )

    table = report(
        test,
        {
            k: v.mean(0)
            for k, v in stacks.items()
        },
    )

    table.to_csv(
        out/"scores.csv",
        index=False,
    )

    print("\n=== H7-A | FIVE-SEED FOLD 8 ===")

    print(
        table.sort_values(
            "group", kind="stable"
        ).round(5).to_string(index=False)
    )

    print("PASS | Original Transformer weights frozen")
    print("PASS | No fold 9/10 or Georgia evaluation")
    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(Path(sys.argv[1]))

    else:
        out = Path("results/hypertrophy_representation_probe")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Results already exist: {out}")

        inputs = [
            A,
            REF,
            u.COHORT,
            u.SOURCE,
            Path("experiments/representation/protocols/H7A.md"),
            *[
                u.u2.SOURCE/f"C_ssl_seed{s}.pt"
                for s in SEEDS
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
            inputs,
            [out],
            "results/_provenance",
            seeds=list(SEEDS),
        )

        if rec["status"] != "completed":
            raise SystemExit(1)
