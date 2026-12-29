"""Confirm frozen observable TCG bases on new development patients."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.optimization import g4d_observable_geometry as g
from reproducibility.provenance import run

a, b, c, d = g.a, g.b, g.c, g.d

SOURCE = Path(
    'results/observable_geometry'
)
ROOT = Path("results/g4e_observable_confirmation_v1")

N, SEED, DRAWS = 512, 27122606, 10000
CANDIDATES = ("pca_40", "regional_64", "pca_64")

FIELDS = [
    "dw_first", "dm_first", "ds_first",
    "dw_second", "dm_second", "ds_second",
]


def select():
    fit, test, _ = g.select()

    with np.load(SOURCE/"bases.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["fit_ecg_id"], fit)
        np.testing.assert_array_equal(z["reconstruction_ecg_id"], test)

    confirmed, _ = d.select()
    prior, _ = b.select()

    meta = pd.read_csv(
        a.META,
        usecols=["ecg_id", "patient_id", "strat_fold", "split"],
    )

    meta = meta[
        meta.split.isin(["train", "validation"])
    ].set_index("ecg_id").sort_index()

    excluded = set(meta.loc[
        np.r_[a.select(), prior, confirmed, fit, test],
        "patient_id",
    ])
    assert len(excluded) == 3200

    dev = meta[
        meta.strat_fold.between(1, 7)
        & ~meta.patient_id.isin(excluded)
    ]

    sample = dev.sample(
        frac=1, random_state=SEED
    ).drop_duplicates("patient_id")

    sample = sample.sample(n=N, random_state=SEED+1)

    assert sample.patient_id.is_unique
    assert not (excluded & set(sample.patient_id))

    return sample.index.to_numpy(), sample.patient_id.to_numpy()


def load():
    with np.load(SOURCE/"bases.npz", allow_pickle=False) as z:
        old = (z["ac15_center"], z["ac15_scale"])
        models = {}

        for name in CANDIDATES:
            B = z[name+"_basis"]
            center = z[name+"_center"]
            scale = z[name+"_scale"]
            floor = z[name+"_floored_scale"]

            assert B.shape == (g.L, int(name.split("_")[-1]))
            assert center.shape == scale.shape == floor.shape == (
                12, B.shape[1]
            )

            np.testing.assert_allclose(
                B.T @ B, np.eye(B.shape[1]), atol=1e-10
            )
            np.testing.assert_array_equal(
                floor, np.maximum(scale, g.FLOOR)
            )

            models[name] = (B, center, scale, floor)

    return old, models


def witness_features(x, base, beats, w, old, models):
    if not len(w):
        return {name: np.empty((0, 4)) for name in models}

    lead = w.lead.map({
        v: i for i, v in enumerate(a.g.LEADS)
    }).to_numpy(dtype=int)

    idx = lead*beats+w.beat_index.to_numpy(dtype=int)

    assert (w.beat_index >= 0).all()
    assert (w.beat_index < beats).all()

    u = x[idx]
    v = u.copy()

    baseline = base[idx]
    shift = w[FIELDS].to_numpy().reshape(-1, 2, 3)

    for i, j in c.PAIRS:
        use = (
            w.pair.to_numpy()
            == a.g.WAVES[i]+a.g.WAVES[j]
        )

        v[use, i] += shift[use, 0, None, :]
        v[use, j] += shift[use, 1, None, :]

    y, z = g.wave(u, baseline), g.wave(v, baseline)

    voltage = a.rms(z-y)

    np.testing.assert_allclose(
        voltage, w.rms_uV.to_numpy(), atol=1e-8
    )

    baseline_drift = g.standardized_delta(
        g.ac15(u, baseline, y),
        g.ac15(v, baseline, z),
        lead, *old,
    )

    result = {}

    for name, (B, center, scale, floor) in models.items():
        p = y @ B/np.sqrt(g.L)
        q = z @ B/np.sqrt(g.L)

        # Measure projected drift before standardizing the coefficients
        physical = np.linalg.norm(q-p, axis=1)

        # An orthogonal projection cannot increase the waveform RMS distance
        assert (physical <= voltage+1e-8).all()

        result[name] = np.column_stack([
            baseline_drift,
            g.standardized_delta(p, q, lead, center, scale),
            g.standardized_delta(p, q, lead, center, floor),
            physical,
        ])

    return result


def summarize(rows, recon, drift, out):
    df = pd.DataFrame(rows, columns=[
        "ecg_id", "variant", "beats", "within5",
        "within_original_fit_rmse",
        "median_rmse", "median_original_fit_rmse",
        "median_drift_delta", "median_floored_delta",
        "witnesses",
    ])

    df.to_csv(out/"patient_metrics.csv", index=False)

    rng = np.random.default_rng(SEED+2)
    n = df.ecg_id.nunique()

    results, stability = [], []

    for name in CANDIDATES:
        p = df[df.variant == name].sort_values("ecg_id")

        r = np.concatenate(recon[name])
        z = np.concatenate(drift[name])

        assert p.beats.sum() == len(r)
        assert p.witnesses.sum() == len(z)

        values = p[[
            "beats", "within5", "within_original_fit_rmse",
        ]].to_numpy()

        medians = p.median_rmse.to_numpy()

        # Chunked patient bootstrap to limit peak memory.
        paired_rng = np.random.default_rng(SEED+2)
        chunks = []

        for start in range(0, DRAWS, 128):
            ix = paired_rng.integers(
                0, n,
                size=(min(128, DRAWS-start), n),
            )

            # Pool event counts within each patient resample before taking ratios
            counts = values[ix].sum(1)

            chunks.append(np.column_stack([
                counts[:, 1]/counts[:, 0],
                counts[:, 2]/counts[:, 0],
                np.median(medians[ix], axis=1),
            ]))

        within, smaller, med = np.concatenate(chunks).T

        results.append([
            name, len(r),
            np.median(r[:, 0]),
            np.quantile(r[:, 0], .95),
            np.quantile(r[:, 1], .95),
            np.quantile(r[:, 2], .95),
            p.within5.sum()/len(r),
            *np.quantile(within, [.025, .975]),
            p.within_original_fit_rmse.sum()/len(r),
            *np.quantile(smaller, [.025, .975]),
            np.median(p.median_rmse),
            *np.quantile(med, [.025, .975]),
        ])

        for col, j in [
            ("median_drift_delta", 1),
            ("median_floored_delta", 2),
        ]:
            v = p[col].dropna().to_numpy()

            if not len(v):
                continue

            boot = np.concatenate([
                np.median(
                    v[rng.integers(
                        0, len(v),
                        size=(min(128, DRAWS-start), len(v)),
                    )],
                    axis=1,
                )
                for start in range(0, DRAWS, 128)
            ])

            stability.append([
                name, col, len(v), len(z),
                np.median(z[:, 0]),
                np.median(z[:, j]),
                np.quantile(z[:, j], .95),
                np.median(v),
                *np.quantile(boot, [.025, .975]),
            ])

    result = pd.DataFrame(results, columns=[
        "variant", "lead_beats",
        "pooled_median_uV", "pooled_p95_uV",
        "peak_p95_uV", "qrs_p95_uV",
        "within5", "within5_low", "within5_high",
        "below_fit_error", "below_fit_low", "below_fit_high",
        "patient_median_uV", "patient_median_low",
        "patient_median_high",
    ])

    result.to_csv(
        out/"reconstruction_confirmation.csv", index=False
    )

    stab = pd.DataFrame(stability, columns=[
        "variant", "contrast", "patients", "witnesses",
        "ac15_median", "candidate_median", "candidate_p95",
        "paired_patient_median_delta", "lower", "upper",
    ])

    stab.to_csv(out/"stability_confirmation.csv", index=False)

    print("=== G4-E FROZEN RECONSTRUCTION ===")
    print(result.round(6).to_string(index=False))

    print("=== G4-E PAIRED WITNESS STABILITY ===")
    print(stab.round(6).to_string(index=False))


def main(out, ids):
    expected, patients = select()

    np.testing.assert_array_equal(ids, expected)

    old, models = load()

    out.mkdir(parents=True, exist_ok=False)

    rows, witnesses = [], []
    recon = {name: [] for name in models}
    drift = {name: [] for name in models}

    for k, eid in enumerate(ids, 1):
        x, base, _, beats = g.read(eid)
        y = g.wave(x, base)

        with np.load(a.archive(eid), allow_pickle=False) as z:
            fit_rmse = z["rmse_mV"].ravel()*1000

        assert fit_rmse.shape == (len(x),)
        assert np.isfinite(fit_rmse).all()
        assert (fit_rmse >= 0).all()

        # Generate and independently verify new cancellation witnesses.
        _, w = d.record(eid)

        witnesses.extend(w)
        w = pd.DataFrame(w, columns=d.WITNESS)

        z = witness_features(
            x, base, beats, w, old, models
        )

        for name, (B, *_) in models.items():
            q = g.fidelity(y, B)

            recon[name].append(q)
            drift[name].append(z[name])

            delta = z[name]

            rows.append([
                eid, name, len(q),
                (q[:, 0] <= 5).sum(),
                (q[:, 0] <= fit_rmse).sum(),
                np.median(q[:, 0]),
                np.median(fit_rmse),
                np.median(delta[:, 1]-delta[:, 0])
                if len(delta) else np.nan,
                np.median(delta[:, 2]-delta[:, 0])
                if len(delta) else np.nan,
                len(delta),
            ])

        if k % 64 == 0 or k == len(ids):
            print("Confirmed", k, "/", len(ids), flush=True)

    np.savez_compressed(
        out/"cohort.npz",
        ecg_id=ids,
        patient_id=patients,
    )

    pd.DataFrame(
        witnesses, columns=d.WITNESS
    ).to_csv(out/"witnesses.csv", index=False)

    np.savez_compressed(
        out/"reconstruction.npz",
        **{k: np.concatenate(v) for k, v in recon.items()},
    )

    np.savez_compressed(
        out/"witness_drift.npz",
        **{k: np.concatenate(v) for k, v in drift.items()},
    )

    print(
        "PASS | Frozen bases, independent patients "
        "and independently verified witnesses"
    )

    summarize(rows, recon, drift, out)

    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(
            Path(sys.argv[1]),
            np.array(sys.argv[2:], dtype=int),
        )
    else:
        ids, _ = select()

        out = Path("results/observable_confirmation")

        record = run(
            root=Path.cwd(),
            command=[
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                str(out), *map(str, ids),
            ],
            inputs=[
                SOURCE/"bases.npz",
                g.SOURCE/"cohort.npz",
                g.SOURCE/"witnesses.csv",
                d.PILOT, c.REFERENCE,
                b.PILOT, a.META, a.DB,
                *map(a.archive, ids),
            ],
            outputs=[out],
            manifest_dir="results/_provenance",
            seeds=[
                a.SEED, a.SEED+1,
                b.SEED, b.SEED+1,
                d.SEED, d.SEED+1,
                g.SEED, g.SEED+1,
                SEED, SEED+1, SEED+2,
            ],
        )

        if record["status"] != "completed":
            raise SystemExit(1)
