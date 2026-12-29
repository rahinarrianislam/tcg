"""G4-D: fixed orthogonal waveform coordinates derived exclusively from TCG."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct

from experiments.optimization import g4c_confirmation as d
from reproducibility.provenance import run

a, b, c = d.a, d.b, d.c

SOURCE = Path(
    'results/joint_geometry_confirmation'
)
ROOT = Path("results/g4d_observable_geometry_v1")

N = 256
SEED = 27122605
K = (31, 40, 64)
L = len(a.g.T)
FLOOR = 10.0
REGIONS = ((0, 68), (68, 120), (120, L))


def select():
    confirmed, patients = d.select()

    with np.load(SOURCE/"cohort.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ecg_id"], confirmed)
        np.testing.assert_array_equal(z["patient_id"], patients)

    w = pd.read_csv(SOURCE/"witnesses.csv")

    assert len(w) == 20235
    assert w.new.sum() == 19983
    assert set(w.ecg_id) == set(confirmed)
    assert not w.duplicated(
        ["ecg_id", "pair", "lead", "beat_index"]
    ).any()

    prior, _ = b.select()

    meta = pd.read_csv(
        a.META,
        usecols=["ecg_id", "patient_id", "strat_fold", "split"],
    )

    meta = meta[
        meta.split.isin(["train", "validation"])
    ].set_index("ecg_id").sort_index()

    old = set(
        meta.loc[np.r_[a.select(), prior, confirmed], "patient_id"]
    )
    assert len(old) == 2688

    dev = meta[
        meta.strat_fold.between(1, 7)
        & ~meta.patient_id.isin(old)
    ]

    dev = dev.sample(
        frac=1, random_state=SEED
    ).drop_duplicates("patient_id")

    chosen = dev.sample(n=2*N, random_state=SEED+1)

    assert chosen.patient_id.is_unique
    assert not (old & set(chosen.patient_id))

    ids = chosen.index.to_numpy()

    return ids[:N], ids[N:], w


def read(eid):
    x, beats = d.read(eid)

    with np.load(a.archive(eid), allow_pickle=False) as z:
        baseline = z["baseline_mV"].astype(float)

    assert baseline.shape == (12, beats)
    assert np.isfinite(baseline).all()

    return (
        x, baseline.ravel(),
        np.repeat(np.arange(12), beats),
        beats,
    )


def wave(x, baseline):
    return d.full(x)+1000*baseline[:, None]


def ac15(x, baseline, voltage):
    # Existing AC15 feature definition before normalization.
    p = x[:, 4, 0]
    n = x[:, 4, 1]*[-1., 1., 1.]
    delta = p-n

    u, v = np.triu_indices(3)

    morph = (voltage-1000*baseline[:, None])/1000
    qrs = morph[:, 68:120]
    late = morph[:, 130:260]

    physiology = np.stack([
        qrs.max(1),
        qrs.min(1),
        np.ptp(qrs, axis=1),
        late.max(1),
        late.min(1),
        a.rms(late),
    ], axis=1)

    return np.column_stack([
        x[:, :4].reshape(-1, 24),
        p+n,
        delta[:, u]*delta[:, v],
        baseline,
        physiology,
    ]).astype(np.float32).astype(float)


def fit(ids):
    total = np.zeros((12, L))
    second = np.zeros((12, L, L))
    fsum = np.zeros((12, 40))
    fsquare = np.zeros((12, 40))
    count = 0

    # Streaming sufficient statistics avoid large waveform caches.
    for i, eid in enumerate(ids, 1):
        x, base, _, beats = read(eid)
        y = wave(x, base)

        f = ac15(x, base, y).reshape(12, beats, 40)
        y = y.reshape(12, beats, L)

        total += y.sum(1)
        second += y.transpose(0, 2, 1) @ y
        fsum += f.sum(1)
        fsquare += (f*f).sum(1)
        count += beats

        if i % 64 == 0:
            print("Basis fit", i, "/", len(ids), flush=True)

    # Pool uncentered second moments across all twelve leads
    moment = second.sum(0)/(12*count)
    mean = total/count

    cov = second/count-mean[:, :, None]*mean[:, None, :]

    fmean = fsum/count
    fscale = np.sqrt(
        np.maximum(fsquare/count-fmean*fmean, 0)
    )
    fscale = np.where(fscale < 1e-7, 1., fscale)

    return moment, mean, cov, fmean, fscale


def bases(moment):
    global_dct = dct(
        np.eye(L), axis=0, norm="ortho"
    ).T

    # Keep each regional cosine basis confined to its own time window
    local = np.zeros((L, L))

    for lo, hi in REGIONS:
        local[lo:hi, lo:hi] = dct(
            np.eye(hi-lo), axis=0, norm="ortho"
        ).T

    # Select regional modes exclusively from development-set energy.
    energy = np.einsum(
        "ik,ij,jk->k", local, moment, local
    )
    order = np.argsort(-energy, kind="stable")

    values, vec = np.linalg.eigh(moment)
    # Reverse the ascending eigenvalue order to retain high-energy modes first
    pca = vec[:, ::-1].copy()

    # Fix eigenvector signs and save the fitted bases.
    pivot = pca[
        np.argmax(abs(pca), axis=0),
        np.arange(L),
    ]
    pca *= np.where(pivot < 0, -1, 1)

    result = {}

    for k in K:
        result[f"dct_{k}"] = global_dct[:, :k]
        result[f"regional_{k}"] = local[:, np.sort(order[:k])]
        result[f"pca_{k}"] = pca[:, :k]

    # Check that each truncated basis still has orthonormal columns
    for B in result.values():
        np.testing.assert_allclose(
            B.T @ B,
            np.eye(B.shape[1]),
            atol=1e-10,
        )

    return result


def stats(B, mean, cov):
    center = mean @ B/np.sqrt(L)

    var = np.einsum(
        "ik,lij,jk->lk", B, cov, B
    )/L

    # Guard against small negative projected variances from roundoff
    scale = np.sqrt(np.maximum(var, 0))

    return center, np.where(scale < 1e-7, 1., scale)


def standardized_delta(u, v, lead, center, scale):
    def z(x):
        return np.clip(
            (x-center[lead])/scale[lead], -10, 10
        )

    return a.rms(z(v)-z(u))


def fidelity(y, B):
    error = y-(y @ B) @ B.T

    return np.column_stack([
        a.rms(error),
        np.max(abs(error), axis=1),
        a.rms(error[:, 68:120]),
        a.rms(error[:, 120:]),
    ])


def main(out, ids):
    train, test, w = select()

    np.testing.assert_array_equal(ids, np.r_[train, test])
    assert len(np.intersect1d(train, test)) == 0

    out.mkdir(parents=True, exist_ok=False)

    moment, mean, cov, fmean, fscale = fit(train)
    basis = bases(moment)

    norm = {
        name: stats(B, mean, cov)
        for name, B in basis.items()
    }

    payload = {
        "fit_ecg_id": train,
        "reconstruction_ecg_id": test,
        "ac15_center": fmean,
        "ac15_scale": fscale,
    }

    for name, B in basis.items():
        center, scale = norm[name]

        payload.update({
            name+"_basis": B,
            name+"_center": center,
            name+"_scale": scale,
            name+"_floored_scale": np.maximum(scale, FLOOR),
        })

    np.savez_compressed(out/"bases.npz", **payload)

    print("PASS | Orthogonal bases and development-only normalization")

    recon = {name: [] for name in basis}
    recon_ids = []

    for i, eid in enumerate(test, 1):
        x, base, _, _ = read(eid)
        y = wave(x, base)

        recon_ids.extend([eid]*len(y))

        for name, B in basis.items():
            recon[name].append(fidelity(y, B))

        if i % 64 == 0:
            print("Reconstruction", i, "/", len(test), flush=True)

    rr = {
        name: np.concatenate(v)
        for name, v in recon.items()
    }

    rows = []

    for name, q in rr.items():
        med = np.median(q, axis=0)
        p95 = np.quantile(q, .95, axis=0)

        rows.append([
            name, basis[name].shape[1],
            med[0], p95[0], p95[1],
            med[2], p95[2], p95[3],
            100*np.mean(q[:, 0] <= 5),
        ])

    table = pd.DataFrame(rows, columns=[
        "variant", "coords",
        "median_rmse_uV", "p95_rmse_uV", "p95_peak_uV",
        "qrs_median_uV", "qrs_p95_uV",
        "post_qrs_p95_uV", "within_5uV_pct",
    ])

    table.to_csv(out/"reconstruction_summary.csv", index=False)

    np.savez_compressed(
        out/"reconstruction.npz",
        ecg_id=recon_ids, **rr,
    )

    print("=== G4-D HELD-OUT RECONSTRUCTION ===")
    print(table.round(4).to_string(index=False))

    drift = {"AC15_40": []}
    drift.update({name: [] for name in basis})

    witness_ids = []
    lead_index = {
        lead: i for i, lead in enumerate(a.g.LEADS)
    }

    fields = [
        "dw_first", "dm_first", "ds_first",
        "dw_second", "dm_second", "ds_second",
    ]

    for k, (eid, group) in enumerate(
        w.groupby("ecg_id", sort=True), 1
    ):
        x, base, _, beats = read(eid)

        lead = group.lead.map(lead_index).to_numpy(dtype=int)
        idx = lead*beats+group.beat_index.to_numpy(dtype=int)

        assert (group.beat_index >= 0).all()
        assert (group.beat_index < beats).all()

        u = x[idx]
        v = u.copy()
        baseline = base[idx]

        shift = group[fields].to_numpy().reshape(-1, 2, 3)

        for i, j in c.PAIRS:
            use = (
                group.pair.to_numpy()
                == a.g.WAVES[i]+a.g.WAVES[j]
            )

            v[use, i] += shift[use, 0, None, :]
            v[use, j] += shift[use, 1, None, :]

        y, z = wave(u, baseline), wave(v, baseline)
        voltage = a.rms(z-y)

        np.testing.assert_allclose(
            voltage,
            group.rms_uV.to_numpy(),
            atol=1e-8,
        )

        witness_ids.extend(group.index.to_list())

        f = ac15(u, baseline, y)
        g = ac15(v, baseline, z)

        drift["AC15_40"].append(
            standardized_delta(
                f, g, lead, fmean, fscale
            )[:, None]
        )

        for name, B in basis.items():
            p = y @ B/np.sqrt(L)
            q = z @ B/np.sqrt(L)

            physical = np.linalg.norm(q-p, axis=1)

            # Contractivity in physical waveform units.
            assert (physical <= voltage+1e-8).all()

            center, scale = norm[name]

            ratio = np.divide(
                physical, voltage,
                out=np.zeros_like(physical),
                where=voltage > 0,
            )

            drift[name].append(np.column_stack([
                standardized_delta(
                    p, q, lead, center, scale
                ),
                standardized_delta(
                    p, q, lead, center,
                    np.maximum(scale, FLOOR),
                ),
                physical,
                ratio,
            ]))

        if k % 64 == 0:
            print(
                "Witness audit", k, "/",
                w.ecg_id.nunique(), flush=True,
            )

    arrays = {
        name: np.concatenate(v)
        for name, v in drift.items()
    }

    assert len(witness_ids) == len(w)
    assert len(set(witness_ids)) == len(w)

    np.savez_compressed(
        out/"witness_drift.npz",
        witness_row=witness_ids,
        **arrays,
    )

    rows = []

    for name, q in arrays.items():
        med = np.median(q, axis=0)
        p95 = np.quantile(q, .95, axis=0)

        rows.append([
            name, med[0], p95[0],
            *(med[1:].tolist()
              if len(med) > 1 else [np.nan]*3),
            p95[1] if len(p95) > 1 else np.nan,
        ])

    report = pd.DataFrame(rows, columns=[
        "variant", "normalized_median", "normalized_p95",
        "floored_median", "physical_median_uV",
        "retained_delta_median", "floored_p95",
    ])

    report.to_csv(out/"stability_summary.csv", index=False)

    print("=== G4-D VERIFIED WITNESS STABILITY ===")
    print(report.round(6).to_string(index=False))

    print(
        "PASS | Every projected perturbation bounded "
        "by full waveform displacement"
    )
    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(
            Path(sys.argv[1]),
            np.array(sys.argv[2:], dtype=int),
        )
    else:
        train, test, w = select()
        ids = np.r_[train, test]

        out = Path("results/observable_geometry")

        record = run(
            root=Path.cwd(),
            command=[
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                str(out), *map(str, ids),
            ],
            inputs=[
                SOURCE/"cohort.npz",
                SOURCE/"witnesses.csv",
                d.PILOT, c.REFERENCE,
                b.PILOT, a.META, a.DB,
                *map(
                    a.archive,
                    np.unique(np.r_[ids, w.ecg_id.to_numpy()]),
                ),
            ],
            outputs=[out],
            manifest_dir="results/_provenance",
            seeds=[
                a.SEED, a.SEED+1,
                b.SEED, b.SEED+1,
                d.SEED, d.SEED+1,
                SEED, SEED+1,
            ],
        )

        if record["status"] != "completed":
            raise SystemExit(1)
