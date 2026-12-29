"""Five-seed confirmation of the locked Regional-64 diagnostic candidate."""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.optimization import g4f_diagnostic_screen as f
from reproducibility.provenance import run

g, a, e = f.g, f.a, f.e

SCREEN = Path(
    'results/diagnostic_geometry_screen/screen'
)
CACHE = SCREEN.parent/"features"

REFERENCE = Path(
    'results/self_supervised_learning/C_ssl_ensemble.npz'
)

ROOT = Path("results/g4f2_regional_confirmation_v1")

NAMES = ("AC15_40", "regional_64")
SEEDS = (42, 43, 44, 45, 46)
DRAWS = 10000
N_BEATS = 24292


def fold9():
    m = pd.read_csv(a.META)

    m = m[
        (m.split == "validation") & (m.strat_fold == 9)
    ].sort_values("ecg_id")

    assert len(m) == 2146
    assert m.ecg_id.is_unique
    assert m.patient_id.nunique() == 1917

    # Reuse the previously verified reference labels, not predictions.
    with np.load(REFERENCE, allow_pickle=False) as z:
        ids, patients = z["ecg_id"], z["patient_id"]
        y, eligible = z["actual"], z["eligible"]

        np.testing.assert_array_equal(z["classes"], f.CLASSES)

    np.testing.assert_array_equal(ids, m.ecg_id)
    np.testing.assert_array_equal(patients, m.patient_id)

    assert y.shape == eligible.shape == (2146, 5)
    assert np.isin(y[eligible], [0, 1]).all()

    np.testing.assert_array_equal(
        np.where(eligible, y, 0).sum(0),
        [495, 268, 540, 955, 515],
    )

    np.testing.assert_array_equal(
        eligible.sum(0),
        [2145, 2145, 2145, 2145, 2133],
    )

    db = pd.read_csv(
        a.DB, usecols=["ecg_id", "patient_id", "strat_fold"]
    ).set_index("ecg_id")

    np.testing.assert_array_equal(
        db.loc[ids, "patient_id"], patients
    )

    assert db.loc[ids, "strat_fold"].eq(9).all()

    return (
        ids, patients,
        np.where(eligible, y, 0).astype(np.float32),
        eligible.astype(bool),
    )


def predict(
    torch, device, features, offsets,
    idx, name, seed, path,
):
    ck = torch.load(
        path, map_location="cpu", weights_only=True
    )

    assert ck["variant"] == name
    assert ck["seed"] == seed
    assert ck["epochs"] == f.EPOCHS
    assert ck["input_dim"] == f.DIMS[name]

    model = f.make_model(torch).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()

    result = []

    with torch.inference_mode():
        for start in range(0, len(idx), f.BATCH):
            x, valid = f.batch(
                features, offsets,
                idx[start:start+f.BATCH],
                f.DIMS[name], torch, device,
            )

            result.append(
                model(x, valid).sigmoid().cpu().numpy()
            )

    p = np.concatenate(result)

    assert p.shape == (len(idx), 5)
    assert np.isfinite(p).all()

    return p


def report(out, ids, patients, y, eligible, pred, fold):
    assert pred.shape == (2, 5, len(ids), 5)

    # Average seed probabilities separately for each representation
    ensemble = pred.mean(axis=1)
    rows = []

    for i, name in enumerate(NAMES):
        for j, seed in enumerate((*SEEDS, "ensemble")):
            p = pred[i, j] if j < 5 else ensemble[i]

            rows.extend([
                [seed, *r]
                for r in f.metrics(y, eligible, p, name)
            ])

    table = pd.DataFrame(rows, columns=[
        "seed", "variant", "class",
        "AUROC", "AP", "F1", "Brier",
    ])

    table.to_csv(out/f"fold{fold}_scores.csv", index=False)

    np.savez_compressed(
        out/f"fold{fold}_predictions.npz",
        ecg_id=ids,
        patient_id=patients,
        actual=y,
        eligible=eligible,
        classes=f.CLASSES,
        variants=NAMES,
        seeds=SEEDS,
        seed_probabilities=pred,
        AC15_40=ensemble[0],
        regional_64=ensemble[1],
    )

    print(f"=== FOLD {fold} | MACRO AND HYP ===")

    print(table[
        table["class"].isin(["MACRO", "HYP"])
    ].round(6).to_string(index=False))

    return ensemble


def train_all(out):
    import torch

    torch.set_num_threads(1)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    assert f.EPOCHS == 8
    assert f.BATCH == 32

    f.smoke(torch, device)

    ids, patients, folds, y, eligible = f.cohort()

    with np.load(CACHE/"cohort.npz", allow_pickle=False) as z:
        for name, v in [
            ("ecg_id", ids),
            ("patient_id", patients),
            ("folds", folds),
            ("actual", y),
            ("eligible", eligible),
        ]:
            np.testing.assert_array_equal(z[name], v)

        offsets = z["offsets"]

    assert len(offsets) == len(ids)+1
    assert offsets[-1] == f.N_BEATS

    tr = np.flatnonzero(folds <= 7)
    va = np.flatnonzero(folds == 8)

    with np.load(SCREEN/"predictions.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids[va])
        np.testing.assert_array_equal(z["patient_id"], patients[va])
        np.testing.assert_array_equal(z["actual"], y[va])
        np.testing.assert_array_equal(z["eligible"], eligible[va])

        prior = {name: z[name] for name in NAMES}

    out.mkdir(parents=True, exist_ok=False)
    all_p = []

    for name in NAMES:
        features = np.load(
            CACHE/(name+".npy"),
            mmap_mode="r",
            allow_pickle=False,
        )

        assert features.shape == (
            f.N_BEATS, 12, f.DIMS[name]
        )

        preds = []

        for seed in SEEDS:
            target = out/name/f"seed{seed}"
            target.mkdir(parents=True)

            ck = target/(name+".pt")

            if seed == 42:
                # Preserve and reproduce the original screening checkpoint.
                shutil.copy2(SCREEN/(name+".pt"), ck)

                p = predict(
                    torch, device, features, offsets,
                    va, name, seed, ck,
                )

                np.testing.assert_allclose(
                    p, prior[name], atol=2e-4, rtol=0
                )

                print(
                    "PASS | Reused seed 42", name,
                    "max_error", abs(p-prior[name]).max(),
                )

            else:
                # Reuse the original matched training implementation.
                original = f.SEED

                try:
                    f.SEED = seed

                    p, count = f.train(
                        torch, device, features, offsets,
                        f.DIMS[name], y, eligible,
                        tr, va, name, target,
                    )

                finally:
                    f.SEED = original

                assert count == 62742

            np.save(
                target/"fold8_probabilities.npy",
                p, allow_pickle=False,
            )

            preds.append(p)

            print("SAVED |", name, seed, flush=True)

            if device.type == "mps":
                torch.mps.empty_cache()

        all_p.append(np.stack(preds))
        del features

    report(
        out,
        ids[va], patients[va],
        y[va], eligible[va],
        np.stack(all_p), 8,
    )

    print("DONE |", out)


def prepare9(out, ids):
    old, models = e.load()

    B, center, _, floor = models["regional_64"]

    arrays = {
        n: np.lib.format.open_memmap(
            out/(n+".npy"),
            mode="w+",
            dtype=np.float32,
            shape=(int(N_BEATS), 12, int(f.DIMS[n])),
        )
        for n in NAMES
    }

    offsets = [0]

    for k, eid in enumerate(ids, 1):
        x, base, lead, beats = g.read(eid)

        assert 1 <= beats <= 33

        v = g.wave(x, base)

        ac = (
            g.ac15(x, base, v)-old[0][lead]
        )/old[1][lead]

        reg = (
            v @ B/np.sqrt(g.L)-center[lead]
        )/floor[lead]

        start = offsets[-1]
        stop = start+int(beats)

        assert stop <= N_BEATS

        for name, values in zip(NAMES, (ac, reg)):
            assert np.isfinite(values).all()

            arrays[name][start:stop] = np.clip(
                values, -10, 10
            ).reshape(
                12, beats, f.DIMS[name]
            ).transpose(1, 0, 2)

        offsets.append(stop)

        if k % 512 == 0 or k == len(ids):
            print(
                "Fold 9 prepared", k, "/", len(ids),
                flush=True,
            )

    assert offsets[-1] == N_BEATS

    for arr in arrays.values():
        arr.flush()

    np.save(
        out/"offsets.npy",
        np.asarray(offsets, dtype=np.int64),
        allow_pickle=False,
    )

    return np.asarray(offsets, dtype=np.int64)


def statistics(y, eligible, patients, ensemble, out):
    # Map repeated ECGs to a shared patient bootstrap weight
    _, inverse = np.unique(patients, return_inverse=True)
    n = inverse.max()+1

    def scores(weights):
        return (
            f.rank_scores(y, eligible, ensemble[1], weights)
            - f.rank_scores(y, eligible, ensemble[0], weights)
        )

    one = np.ones((1, len(y)))

    for name, p in zip(NAMES, ensemble):
        frame = pd.DataFrame(
            f.metrics(y, eligible, p, name),
            columns=[
                "variant", "class",
                "AUROC", "AP", "F1", "Brier",
            ],
        ).set_index("class")

        np.testing.assert_allclose(
            f.rank_scores(y, eligible, p, one)[0],
            frame.loc[
                ["MACRO", "HYP"], ["AUROC", "AP"]
            ].to_numpy().ravel(),
            atol=1e-10,
        )

    point = scores(one)[0]

    rng = np.random.default_rng(27122607)
    blocks = []

    for start in range(0, DRAWS, 64):
        w = rng.multinomial(
            n, np.full(n, 1/n),
            size=min(64, DRAWS-start),
        )[:, inverse].astype(float)

        blocks.append(scores(w))

    draws = np.concatenate(blocks)

    assert np.isfinite(draws).all()

    se = draws.std(0, ddof=1)
    active = se > 1e-12

    # Use the largest standardized deviation per draw for simultaneous intervals
    critical = np.quantile(
        abs(
            (draws[:, active]-point[active])/se[active]
        ).max(1),
        .95,
    ) if active.any() else 0.

    table = pd.DataFrame({
        "metric": [
            "macro_AUROC", "macro_AP",
            "HYP_AUROC", "HYP_AP",
        ],
        "difference": point,
        "adjusted_lower": point-critical*se,
        "adjusted_upper": point+critical*se,
    })

    table.to_csv(out/"fold9_paired_statistics.csv", index=False)

    np.savez_compressed(
        out/"bootstrap.npz", draws=draws
    )

    print("=== FOLD 9 | LOCKED REGIONAL-64 MINUS AC15 ===")
    print(table.round(6).to_string(index=False))


def evaluate(trained, out):
    import torch

    torch.set_num_threads(1)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    ids, patients, y, eligible = fold9()

    with np.load(
        trained/"fold8_predictions.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(z["seeds"], SEEDS)
        np.testing.assert_array_equal(z["variants"], NAMES)

        assert not np.intersect1d(ids, z["ecg_id"]).size

        assert not np.intersect1d(
            patients, z["patient_id"]
        ).size

    out.mkdir(parents=True, exist_ok=False)

    cache = out/"features"
    cache.mkdir()

    offsets = prepare9(cache, ids)

    pred = []

    for name in NAMES:
        features = np.load(
            cache/(name+".npy"),
            mmap_mode="r",
            allow_pickle=False,
        )

        assert features.shape == (
            N_BEATS, 12, f.DIMS[name]
        )

        pred.append(np.stack([
            predict(
                torch, device, features, offsets,
                np.arange(len(ids)), name, seed,
                trained/name/f"seed{seed}"/(name+".pt"),
            )
            for seed in SEEDS
        ]))

        print("Evaluated |", name, flush=True)

    ensemble = report(
        out, ids, patients, y, eligible, np.stack(pred), 9
    )

    statistics(y, eligible, patients, ensemble, out)

    print("DONE |", out)


def launch():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "results/reproduction/regional_geometry_confirmation"
        ),
    )
    args = parser.parse_args()

    root = args.out

    if root.is_symlink():
        raise ValueError(f"Historical output alias: {root}")

    stages = (
        ("train", "validation")
        if args.trained is None
        else ("validation",)
    )

    for stage in stages:
        target = root / stage

        if target.exists() or target.is_symlink():
            raise FileExistsError(target)

    if args.trained is not None:
        if not args.trained.is_dir():
            raise FileNotFoundError(args.trained)

    root.mkdir(parents=True, exist_ok=True)

    trained = args.trained

    if trained is None:
        trained = root/"train"

        inputs = [
            CACHE,
            SCREEN/"predictions.npz",
            SCREEN/"AC15_40.pt",
            SCREEN/"regional_64.pt",
            f.CONFIRM/"reconstruction_confirmation.csv",
            f.CONFIRM/"stability_confirmation.csv",
            a.META, a.DB, f.AUDIT,
        ]

        result = run(
            root=Path.cwd(),
            command=[
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                "_train", str(trained),
            ],
            inputs=inputs,
            outputs=[trained],
            manifest_dir="results/_provenance",
            seeds=list(SEEDS),
        )

        if result["status"] != "completed":
            raise SystemExit(1)

    ids, *_ = fold9()
    out = root/"validation"

    result = run(
        root=Path.cwd(),
        command=[
            sys.executable, "-B", "-u",
            "-m", __spec__.name,
            "_evaluate", str(trained), str(out),
        ],
        inputs=[
            trained, REFERENCE, e.SOURCE/"bases.npz",
            a.META, a.DB, *map(a.archive, ids),
        ],
        outputs=[out],
        manifest_dir="results/_provenance",
        seeds=[27122607],
    )

    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_train":
        train_all(Path(sys.argv[2]))

    elif len(sys.argv) > 1 and sys.argv[1] == "_evaluate":
        evaluate(Path(sys.argv[2]), Path(sys.argv[3]))

    else:
        launch()
