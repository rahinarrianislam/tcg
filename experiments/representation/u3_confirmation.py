"""U3-C: five-seed reduced-lead distillation confirmation."""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.representation import u3_cross_lead_distillation as u
from experiments.optimization import g4f2_confirmation as v
from reproducibility.provenance import run

ROOT = Path("results/u3_confirmation_v1")

SCREEN = Path(
    'results/cross_lead_distillation'
)

U2 = Path(
    'results/variable_lead_transformer'
)

SEEDS = (42, 43, 44, 45, 46)
ARMS = ("supervised", "distilled")
NAMES = ("frozen", *ARMS)

DRAWS = 10000


def checkpoint(seed):
    return u.u2.SOURCE/f"C_ssl_seed{seed}.pt"


def select(seed):
    u.SEED = seed
    u.CKPT = checkpoint(seed)


def adapter(seed, name, path):
    select(seed)

    z = torch.load(
        path, map_location="cpu", weights_only=True
    )

    # Check the training configuration before loading the adapter
    assert z["seed"] == seed
    assert z["strategy"] == name
    assert z["epochs"] == u.EPOCHS
    assert tuple(z["configs"]) == u.NAMES
    assert z["temperature"] == u.TEMP
    assert z["alpha"] == u.ALPHA

    model = u.Adapter()

    model.adapter.load_state_dict(
        z["adapter"], strict=True
    )

    return model.eval()


def report(out, fold, ids, pid, y, e, pred):
    names = tuple(pred)

    seed_p = np.stack([
        np.stack(pred[n]) for n in names
    ])

    assert seed_p.shape == (
        len(names), 5, len(u.NAMES), len(ids), 5
    )

    assert np.isfinite(seed_p).all()

    ensemble = {
        n: p.mean(0)
        for n, p in zip(names, seed_p)
    }

    rows = []

    for n, p in zip(names, seed_p):
        for seed, a in zip(
            (*SEEDS, "ensemble"),
            [*p, ensemble[n]],
        ):
            for j, config in enumerate(u.NAMES):
                rows.extend([
                    [seed, config, *r]
                    for r in u.g.metrics(y, e, a[j], n)
                ])

    table = pd.DataFrame(rows, columns=[
        "seed", "config", "variant", "class",
        "AUROC", "AP", "F1", "Brier",
    ])

    table.to_csv(
        out/f"fold{fold}_scores.csv", index=False
    )

    np.savez_compressed(
        out/f"fold{fold}_predictions.npz",
        ecg_id=ids,
        patient_id=pid,
        actual=y,
        eligible=e,
        seeds=np.array(SEEDS),
        configs=np.array(u.NAMES),
        classes=np.array(u.g.CLASSES),
        strategies=np.array(names),
        seed_probabilities=seed_p,
        **ensemble,
    )

    print(f"=== FOLD {fold} | FIVE-SEED ENSEMBLES ===")

    print(
        table[
            (table.seed == "ensemble")
            & table["class"].isin(["MACRO", "HYP"])
        ].round(6).to_string(index=False)
    )

    return ensemble


def train_all(out):

    out.mkdir(
        parents=True, exist_ok=False
    )

    ids, pid, y, e, off, ti, si, _ = u.ua3.cohort()

    x = np.load(
        u.SOURCE, mmap_mode="r", allow_pickle=False
    )

    assert x.shape == (192709, 12, 40)

    with np.load(
        SCREEN/"fold8_predictions.npz",
        allow_pickle=False,
    ) as z:

        for k, a in [
            ("ecg_id", ids[si]),
            ("patient_id", pid[si]),
            ("actual", y[si]),
            ("eligible", e[si]),
            ("configs", u.NAMES),
            ("classes", u.g.CLASSES),
        ]:
            np.testing.assert_array_equal(z[k], a)

        prior = {n: z[n] for n in NAMES}

    pred = {n: [] for n in NAMES}

    for seed in SEEDS:

        select(seed)

        d = out/f"seed{seed}"
        d.mkdir()

        base = u.u2.load_frozen(seed).eval()

        frozen = u.infer(base, x, off, si)
        pred["frozen"].append(frozen)

        # Reuse the seed 42 screen and generate teacher targets for new seeds
        teacher = (
            None if seed == 42
            else u.teacher_logits(base, x, off, ti)
        )

        del base

        for name in ARMS:

            if seed == 42:
                path = SCREEN/f"{name}.pt"

                model = adapter(seed, name, path)

                shutil.copy2(
                    path, d/f"{name}.pt"
                )

            else:
                model = u.train_model(
                    name, x, off, ti,
                    y, e, teacher, d,
                )

            p = u.infer(model, x, off, si)

            np.testing.assert_allclose(
                p[0], frozen[0],
                atol=1e-6, rtol=1e-6,
            )

            pred[name].append(p)

            del model

        if seed == 42:
            for n in NAMES:
                np.testing.assert_allclose(
                    pred[n][-1], prior[n],
                    atol=2e-5, rtol=2e-5,
                )

            print(
                "PASS | Original seed 42 reproduced; "
                "adapters reused"
            )

        print("SAVED | U3 seed", seed, flush=True)

        if u.DEVICE.type == "mps":
            torch.mps.empty_cache()

    report(
        out, 8, ids[si], pid[si],
        y[si], e[si], pred,
    )

    print(
        "PASS | All training completed; "
        "no fold 9 model inputs"
    )

    print("DONE |", out)


def offsets9(ids):

    with np.load(
        u.ua3.CACHE, allow_pickle=False
    ) as z:
        cid, off = z["ecg_id"], z["offsets"]

    lookup = {
        int(k): i for i, k in enumerate(cid)
    }

    idx = np.array([
        lookup[int(k)] for k in ids
    ])

    # Recover beat counts in fold 9 ECG order
    lengths = off[idx+1]-off[idx]

    offsets = np.r_[
        0, np.cumsum(lengths, dtype=np.int64)
    ]

    assert offsets[-1] == 24292

    return offsets


def read_u2(name, ids, pid, y, e):

    with np.load(
        U2/f"{name}_confirm_ensemble.npz",
        allow_pickle=False,
    ) as z:

        for k, a in [
            ("ecg_id", ids),
            ("patient_id", pid),
            ("actual", y),
            ("eligible", e),
            ("classes", u.g.CLASSES),
            ("seeds", SEEDS),
            ("configs", u.NAMES),
        ]:
            np.testing.assert_array_equal(z[k], a)

        p = z["seed_probabilities"]

        np.testing.assert_allclose(
            p.mean(0),
            z["probabilities"],
            atol=1e-7,
        )

    assert p.shape == (
        5, len(u.NAMES), len(ids), 5
    )

    assert np.isfinite(p).all()

    return p


def statistics(y, e, pid, pred, out):

    pairs = [
        ("supervised", "frozen"),
        ("distilled", "frozen"),
        ("distilled", "supervised"),
        ("distilled", "U2_variable"),
    ]

    leads = ("I", "II")
    endpoints = ("macro_AP", "HYP_AP")

    ix = [
        u.NAMES.index(k) for k in leads
    ]

    def contrasts(w):

        scores = {
            n: np.stack([
                u.g.rank_scores(
                    y, e, p[j], w
                )[:, [1, 3]]
                for j in ix
            ], axis=1)
            for n, p in pred.items()
        }

        return np.concatenate([
            (scores[a]-scores[b]).reshape(len(w), 4)
            for a, b in pairs
        ], axis=1)

    point = contrasts(
        np.ones((1, len(y)))
    )[0]

    _, inv = np.unique(
        pid, return_inverse=True
    )

    n = inv.max()+1

    rng = np.random.default_rng(271228)
    blocks = []

    for b in range(0, DRAWS, 64):

        w = rng.multinomial(
            n,
            np.full(n, 1/n),
            size=min(64, DRAWS-b),
        )[:, inv].astype(float)

        blocks.append(contrasts(w))

    draws = np.concatenate(blocks)

    # Four comparisons across two single leads and two AP endpoints
    assert draws.shape == (DRAWS, 16)
    assert np.isfinite(draws).all()

    se = draws.std(0, ddof=1)
    active = se > 1e-12

    critical = (
        np.quantile(
            abs(
                (draws[:, active]-point[active])
                / se[active]
            ).max(1),
            .95,
        )
        if active.any() else 0.
    )

    rows = []

    for i, (a, b) in enumerate(pairs):
        for j, lead in enumerate(leads):
            for k, metric in enumerate(endpoints):

                t = 4*i+2*j+k

                rows.append([
                    a, b, lead, metric,
                    point[t],
                    point[t]-critical*se[t],
                    point[t]+critical*se[t],
                ])

    table = pd.DataFrame(rows, columns=[
        "candidate", "reference", "lead", "metric",
        "difference", "adjusted_lower", "adjusted_upper",
    ])

    table.to_csv(
        out/"fold9_paired_statistics.csv",
        index=False,
    )

    np.savez_compressed(
        out/"bootstrap.npz", draws=draws
    )

    print(
        "=== FOLD 9 | LOCKED SINGLE-LEAD AP CONTRASTS ==="
    )

    print(table.round(6).to_string(index=False))


def evaluate(trained, out):

    ids, pid, y, e = v.fold9()

    with np.load(
        trained/"fold8_predictions.npz",
        allow_pickle=False,
    ) as z:

        np.testing.assert_array_equal(
            z["seeds"], SEEDS
        )

        np.testing.assert_array_equal(
            z["strategies"], NAMES
        )

        assert not np.intersect1d(
            z["ecg_id"], ids
        ).size

        assert not np.intersect1d(
            z["patient_id"], pid
        ).size

    out.mkdir(
        parents=True, exist_ok=False
    )

    # Rebuild beat offsets for the fold 9 feature array
    off = offsets9(ids)

    x, _, _ = u.ua3.extract_development(
        out/"original_40.npy", ids, off
    )

    assert x.shape == (24292, 12, 40)

    frozen = read_u2(
        "frozen", ids, pid, y, e
    )

    variable = read_u2(
        "variable", ids, pid, y, e
    )

    with np.load(
        v.REFERENCE, allow_pickle=False
    ) as z:

        np.testing.assert_array_equal(
            z["ecg_id"], ids
        )

        np.testing.assert_allclose(
            frozen[:, 0],
            z["seed_probabilities"],
            atol=1e-6, rtol=1e-6,
        )

    pred = {
        "frozen": frozen,
        "supervised": [],
        "distilled": [],
        "U2_variable": variable,
    }

    for i, seed in enumerate(SEEDS):

        select(seed)

        for name in ARMS:

            model = adapter(
                seed, name,
                trained/f"seed{seed}"/f"{name}.pt",
            )

            p = u.infer(
                model, x, off,
                np.arange(len(ids)),
            )

            np.testing.assert_allclose(
                p[0], frozen[i, 0],
                atol=2e-6, rtol=2e-6,
            )

            pred[name].append(p)

            del model

        print(
            "PASS | Fold 9 full-lead reproduction",
            seed, flush=True,
        )

        if u.DEVICE.type == "mps":
            torch.mps.empty_cache()

    # Compute paired statistics from the ensemble predictions
    ensemble = report(
        out, 9, ids, pid, y, e, pred
    )

    statistics(y, e, pid, ensemble, out)

    print(
        "PASS | U2 comparison matched; "
        "fold 10 and Georgia unopened"
    )

    print("DONE |", out)


def launch():

    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", type=Path)
    args = parser.parse_args()

    root = Path("results/cross_lead_confirmation")
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"Results already exist: {root}")

    trained = args.trained

    def execute(arguments, inputs, out):

        status = run(
            Path.cwd(),
            [
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                *arguments,
            ],
            inputs,
            [out],
            "results/_provenance",
            seeds=[*SEEDS, 271228],
        )

        if status["status"] != "completed":
            raise SystemExit(1)

    if trained is None:

        trained = root/"train"

        execute(
            ["_train", str(trained)],
            [
                u.SOURCE,
                u.COHORT,
                SCREEN/"fold8_predictions.npz",
                *[SCREEN/f"{n}.pt" for n in ARMS],
                *map(checkpoint, SEEDS),
            ],
            trained,
        )

    out = root/"validation"

    execute(
        ["_evaluate", str(trained), str(out)],
        [
            trained,
            u.ua3.CACHE,
            v.REFERENCE,
            v.a.META,
            v.a.DB,
            U2/"frozen_confirm_ensemble.npz",
            U2/"variable_confirm_ensemble.npz",
            *map(checkpoint, SEEDS),
        ],
        out,
    )


if __name__ == "__main__":

    if len(sys.argv)>1 and sys.argv[1]=="_train":
        train_all(Path(sys.argv[2]))

    elif len(sys.argv)>1 and sys.argv[1]=="_evaluate":
        evaluate(Path(sys.argv[2]), Path(sys.argv[3]))

    else:
        launch()
