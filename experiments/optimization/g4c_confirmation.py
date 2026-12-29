"""Independent-patient confirmation of bounded finite joint cancellation."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erfc

from experiments.optimization import g4c_joint_geometry as c
from reproducibility.provenance import run

a, b = c.a, c.b

PILOT = Path(
    'results/joint_geometry/patient_counts.csv'
)
ROOT = Path("results/g4c_confirmation_v1")
N, SEED, DRAWS = 512, 27122604, 10000

COLS = [
    "total", "amp_feasible", "amp_strict",
    "joint_feasible", "joint_strict",
    "union_strict", "new_strict", "local_cos_ge_092",
]

WITNESS = [
    "ecg_id", "pair", "lead", "beat_index", "new",
    "first_rms_uV", "second_rms_uV", "rms_uV", "peak_uV",
    "dw_first", "dm_first", "ds_first",
    "dw_second", "dm_second", "ds_second",
]


def select():
    pilot_ids, _ = c.select()
    table = pd.read_csv(PILOT)

    assert len(table) == 2*len(pilot_ids)
    assert set(table.ecg_id) == set(pilot_ids)
    assert not table.duplicated(["ecg_id", "pair"]).any()

    np.testing.assert_array_equal(
        table.groupby("pair")[
            ["amp_strict", "joint_strict", "new_strict"]
        ].sum().loc[["QR", "RS"]].to_numpy(),
        [[45, 2474, 2445], [52, 2852, 2814]],
    )

    previous, _ = b.select()

    meta = pd.read_csv(
        a.META,
        usecols=["ecg_id", "patient_id", "strat_fold", "split"],
    )
    meta = meta[
        meta.split.isin(["train", "validation"])
    ].set_index("ecg_id").sort_index()

    excluded = set(
        meta.loc[np.r_[a.select(), previous], "patient_id"]
    )
    assert len(excluded) == 2176

    dev = meta[
        meta.strat_fold.between(1, 7)
        & ~meta.patient_id.isin(excluded)
    ]

    sample = dev.sample(
        frac=1, random_state=SEED
    ).drop_duplicates("patient_id")

    sample = sample.sample(n=N, random_state=SEED+1)

    assert sample.patient_id.is_unique
    assert not (set(sample.patient_id) & excluded)

    return sample.index.to_numpy(), sample.patient_id.to_numpy()


def read(eid):
    with np.load(a.archive(eid), allow_pickle=False) as z:
        assert z["ecg_id"].item() == eid
        assert z["sampling_hz"].item() == 360
        assert tuple(z["fields"]) == (
            "weight_mV", "midpoint_ms", "spread_ms"
        )
        assert tuple(z["components"]) == tuple(
            w+t for w in a.g.WAVES for t in "+-"
        )
        assert tuple(
            str(i).upper() for i in z["leads"]
        ) == tuple(i.upper() for i in a.g.LEADS)

        beats = len(z["qrs_samples"])
        assert z["tensor"].shape == (12, 10, 3, beats)
        assert z["converged"].shape == (12, beats)
        assert z["converged"].all()

        x = z["tensor"].astype(float).transpose(
            0, 3, 1, 2
        ).reshape(-1, 5, 2, 3)

    assert np.isfinite(x).all() and beats > 0

    return x, beats


def full(x):
    # Independent full-wave decoding; fixed baseline cancels.
    w, m, s = np.moveaxis(x, -1, 0)
    direction = np.array([1, 1, 1, 1, -1])[None, :, None, None]
    z = direction*(a.g.T-m[..., None])/s[..., None]
    f = .5*erfc(-z/np.sqrt(2))

    return 1000*(
        (w[:, :, 0, None]*f[:, :, 0]
         - w[:, :, 1, None]*f[:, :, 1])
        * np.array([1, -1, 1, -1, 1])[None, :, None]
    ).sum(axis=1)


def audit(x, i, j, shift, expected, peak):
    # Apply each shift separately before testing their combined effect
    one, two = x.copy(), x.copy()

    one[:, i] += shift[:, 0, None, :]
    two[:, j] += shift[:, 1, None, :]

    both = one.copy()
    both[:, j] = two[:, j]

    for k in (i, j):
        lo, hi, smin, smax, cap = a.g.BOUNDS[k]

        assert (
            both[:, k] >= np.array([0, lo, smin])-1e-9
        ).all()

        assert (
            both[:, k] <= np.array([cap, hi, smax])+1e-9
        ).all()

    # Confirm that the original amplitude-pair penalty is preserved.
    np.testing.assert_allclose(
        both[:, :, 0, 0]-both[:, :, 1, 0],
        x[:, :, 0, 0]-x[:, :, 1, 0],
        atol=1e-12,
    )

    # Measure all three changes against the same decoded waveform
    base = full(x)
    d1 = full(one)-base
    d2 = full(two)-base
    d = full(both)-base

    rms1, rms2, rms = a.rms(d1), a.rms(d2), a.rms(d)
    pk = np.max(abs(d), axis=1)

    assert (abs(rms1-5) <= .005+1e-8).all()
    assert (abs(rms2-5) <= .005+1e-8).all()

    # Verify samplewise additivity before checking RMS and peak limits
    np.testing.assert_allclose(d, d1+d2, atol=1e-8)
    np.testing.assert_allclose(rms, expected, atol=1e-8)
    np.testing.assert_allclose(pk, peak, atol=1e-8)

    assert (rms <= 2+1e-8).all()
    assert (pk <= 10+1e-8).all()

    return np.column_stack([rms1, rms2, rms, pk])


def record(eid):
    x, beats = read(eid)

    np.testing.assert_allclose(
        full(x),
        sum(c.decode(x[:, j], j) for j in range(5)),
        atol=1e-8,
    )

    control = a.compare(x)
    amp = {j: c.amplitude(x[:, j], j) for j in (1, 2, 3)}
    geo = {j: c.geometry(x[:, j], j) for j in (1, 2, 3)}

    rows, witnesses = [], []

    for i, j in c.PAIRS:
        name = a.g.WAVES[i]+a.g.WAVES[j]

        f, h, *_ = c.evaluate_pair(
            amp[i], amp[j],
            [(0, 0), (0, 1), (1, 0), (1, 1)],
        )

        np.testing.assert_array_equal(
            [len(x), f.sum(), h.sum()],
            control[a.PAIRS.index((i, j)), [0, 1, 3]],
        )

        di, dj, corr = c.optimal(geo[i], geo[j])

        l = [
            c.finite(x[:, i], i, di),
            c.finite(x[:, i], i, -di),
        ]
        r = [
            c.finite(x[:, j], j, dj),
            c.finite(x[:, j], j, -dj),
        ]

        ff, hh, err, pk, shift = c.evaluate_pair(
            l, r, [(0, 0), (1, 1)]
        )

        new = hh & ~h

        rows.append([
            eid, name, len(x),
            f.sum(), h.sum(),
            ff.sum(), hh.sum(),
            (h | hh).sum(), new.sum(),
            (corr >= .92).sum(),
        ])

        idx = np.flatnonzero(hh)

        if len(idx):
            metrics = audit(
                x[idx], i, j, shift[idx], err[idx], pk[idx]
            )

            for t, m in enumerate(idx):
                witnesses.append([
                    eid, name, a.g.LEADS[m//beats],
                    m % beats, int(new[m]),
                    *metrics[t], *shift[m].ravel(),
                ])

    return rows, witnesses


def summarize(df, w, out):
    table = df.groupby("pair")[COLS].sum()

    table["amp_pct_all"] = 100*table.amp_strict/table.total
    table["joint_pct_all"] = 100*table.joint_strict/table.total
    table["new_pct_all"] = 100*table.new_strict/table.total

    table.to_csv(out/"pair_summary.csv")

    patient = df.groupby("ecg_id")[COLS].sum()

    q = patient[[
        "total", "amp_strict", "joint_strict",
        "union_strict", "new_strict",
    ]].to_numpy()

    n = len(q)
    assert (q[:, 3] == q[:, 1]+q[:, 4]).all()

    rows = []

    for j, name in enumerate(
        ["amp", "joint", "union", "new"], 1
    ):
        k = int((q[:, j] > 0).sum())
        lo, hi = b.wilson(k, n)

        rows.append([
            name+"_patients", k, n,
            k/n, lo, hi, "Wilson 95%",
        ])

    # Clustered bootstrap preserving all within-patient dependence.
    rng = np.random.default_rng(SEED+2)
    draws = []

    for start in range(0, DRAWS, 64):
        z = q[rng.integers(
            0, n, size=(min(64, DRAWS-start), n)
        )]

        counts = z.sum(axis=1)
        extra = (
            (z[:, :, 3] > 0).sum(1)
            - (z[:, :, 1] > 0).sum(1)
        )

        draws.append(np.column_stack([
            counts[:, 4]/counts[:, 0], extra/n,
        ]))

    draws = np.concatenate(draws)

    num = q[:, 4].sum()
    den = q[:, 0].sum()
    k = int(
        (q[:, 3] > 0).sum()-(q[:, 1] > 0).sum()
    )

    for name, num, den, j in [
        ("new_strict_per_all", num, den, 0),
        ("additional_patients", k, n, 1),
    ]:
        lo, hi = np.quantile(draws[:, j], [.025, .975])

        rows.append([
            name, num, den, num/den,
            lo, hi, "Patient bootstrap 95%",
        ])

    endpoints = pd.DataFrame(rows, columns=[
        "endpoint", "numerator", "denominator",
        "rate", "lower", "upper", "method",
    ])

    endpoints.to_csv(out/"primary_endpoints.csv", index=False)
    np.savez_compressed(out/"bootstrap.npz", draws=draws)

    print("=== LOCKED REPLICATION ENDPOINTS ===")
    print(endpoints.round(6).to_string(index=False))

    print("=== PAIR RESULTS ===")
    print(table.round(4).to_string())

    assert len(w) == int(q[:, 2].sum())
    assert int(w.new.sum()) == int(q[:, 4].sum())

    if len(w):
        quant = w[WITNESS[7:]].abs().quantile(
            [.05, .5, .95, 1.]
        )
        quant.to_csv(out/"witness_quantiles.csv")

        print("=== VERIFIED WITNESSES | ABSOLUTE CHANGES ===")
        print(quant.round(5).to_string())


def main(out, ids):
    expected, patients = select()
    np.testing.assert_array_equal(ids, expected)

    c.verify()
    out.mkdir(parents=True, exist_ok=False)

    rows, witnesses = [], []

    for k, eid in enumerate(ids, 1):
        r, w = record(eid)
        rows.extend(r)
        witnesses.extend(w)

        if k % 64 == 0 or k == len(ids):
            print("Processed", k, "/", len(ids), flush=True)

    df = pd.DataFrame(
        rows, columns=["ecg_id", "pair", *COLS]
    )
    w = pd.DataFrame(witnesses, columns=WITNESS)

    df.to_csv(out/"patient_counts.csv", index=False)
    w.to_csv(out/"witnesses.csv", index=False)

    np.savez_compressed(
        out/"cohort.npz",
        ecg_id=ids,
        patient_id=patients,
    )

    print(
        "PASS | G4-A/B/C patients excluded; "
        "finite witnesses independently decoded"
    )

    summarize(df, w, out)
    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(
            Path(sys.argv[1]),
            np.array(sys.argv[2:], dtype=int),
        )
    else:
        ids, _ = select()
        out = Path("results/joint_geometry_confirmation")

        result = run(
            root=Path.cwd(),
            command=[
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                str(out), *map(str, ids),
            ],
            inputs=[
                PILOT, c.REFERENCE, b.PILOT,
                a.META, a.DB, *map(a.archive, ids),
            ],
            outputs=[out],
            manifest_dir="results/_provenance",
            seeds=[
                a.SEED, a.SEED+1,
                b.SEED, b.SEED+1,
                71, SEED, SEED+1, SEED+2,
            ],
        )

        if result["status"] != "completed":
            raise SystemExit(1)
