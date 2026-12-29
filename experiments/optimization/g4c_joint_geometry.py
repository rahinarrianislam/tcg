"""G4-C: finite verification of common-parameter cross-wave directions."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from experiments.optimization import g4a_cross_wave as a
from experiments.optimization import g4b_cross_wave_confirmation as b
from reproducibility.provenance import run

REFERENCE = Path(
    'results/cross_wave_confirmation/counts.npz'
)
ROOT = Path("results/g4c_joint_geometry_v1")
N = 128
PAIRS = [(1, 2), (2, 3)]
SCALE = np.array([.1, 5., 5.])


def select():
    with np.load(REFERENCE, allow_pickle=False) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        counts = z["counts"]

    expected, expected_patients = b.select()
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(patients, expected_patients)
    assert counts.shape == (2048, 10, 5)
    assert counts[:, b.PRIMARY, 3].sum() == 1602
    return ids[:N], counts[:N]


def decode(x, j):
    direction = -1 if j == 4 else 1
    w, m, s = np.moveaxis(x, -1, 0)
    f = ndtr(
        direction * (a.g.T - m[..., None]) / s[..., None]
    )
    return 1000 * a.SIGNS[j] * (
        w[:, 0, None] * f[:, 0]
        - w[:, 1, None] * f[:, 1]
    )


def jacobian(x, j):
    w, m, s = np.moveaxis(x, -1, 0)
    d = -1 if j == 4 else 1
    z = d * (a.g.T - m[..., None]) / s[..., None]
    phi = np.exp(-z*z/2) / np.sqrt(2*np.pi)
    f = ndtr(z)

    dm = -d*w[..., None]*phi/s[..., None]
    ds = -w[..., None]*z*phi/s[..., None]

    mat = np.stack([
        f[:, 0] - f[:, 1],
        dm[:, 0] - dm[:, 1],
        ds[:, 0] - ds[:, 1],
    ], axis=-1)

    return 1000*a.SIGNS[j]*mat


def geometry(x, j):
    mat = jacobian(x, j)*SCALE/np.sqrt(len(a.g.T))
    u, s, vh = np.linalg.svd(mat, full_matrices=False)

    # Apply absolute and relative cutoffs before inverting singular values
    active = s > np.maximum(1e-8, 1e-6*s[:, :1])
    inv = np.divide(
        1., s, out=np.zeros_like(s), where=active
    )

    return u*active[:, None, :], inv, vh


def optimal(left, right):
    u, si, v = left
    q, ti, w = right

    # Find the most closely aligned directions in the two tangent spaces
    l, corr, rh = np.linalg.svd(
        u.transpose(0, 2, 1) @ q,
        full_matrices=False,
    )

    di = 5*SCALE*np.einsum(
        "nji,nj->ni", v, si*l[:, :, 0]
    )
    # Reverse the second direction so the waveform changes cancel locally
    dj = -5*SCALE*np.einsum(
        "nji,nj->ni", w, ti*rh[:, 0, :]
    )

    return di, dj, np.clip(corr[:, 0], 0, 1)


def finite(x, j, direction):
    lo, hi, smin, smax, cap = a.g.BOUNDS[j]
    lower = np.array([[a.LOW[j], lo, smin]]*2)
    upper = np.array([
        [cap, hi, smax],
        [cap, hi, 150 if j == 4 else smax],
    ])

    assert (x >= lower-1e-9).all()
    assert (x <= upper+1e-9).all()

    d = direction[:, None, :]
    # Measure each coordinate's distance to the bound it approaches
    room = np.where(d > 0, upper-x, x-lower)
    limit = np.divide(
        room, abs(d),
        out=np.full_like(x, np.inf),
        where=abs(d) > 1e-14,
    )
    top = np.clip(limit.min(axis=(1, 2)), 0, 4)
    base = decode(x, j)

    # Certify finite displacements using the nonlinear decoder.
    endpoint = decode(x+top[:, None, None]*d, j)-base
    ok = (top > 0) & (a.rms(endpoint) >= 5)

    ix = np.flatnonzero(ok)
    low = np.zeros(len(ix))
    high = top[ix]
    xx, dd, bb = x[ix], d[ix], base[ix]

    for _ in range(20):
        # Bisect the step size to target a 5 µV RMS waveform change
        mid = (low+high)/2
        rms = a.rms(
            decode(xx+mid[:, None, None]*dd, j)-bb
        )
        high = np.where(rms >= 5, mid, high)
        low = np.where(rms >= 5, low, mid)

    shift = np.zeros_like(direction)
    shift[ix] = high[:, None]*direction[ix]
    changed = x+shift[:, None, :]
    delta = decode(changed, j)-base

    ok &= abs(a.rms(delta)-5) <= .005
    ok &= (
        (changed >= lower-1e-9)
        & (changed <= upper+1e-9)
    ).all(axis=(1, 2))

    return delta, ok, shift


def amplitude(x, j):
    base = decode(x, j)
    basis = jacobian(x, j)[:, :, 0]
    mag = a.rms(basis)
    step = np.divide(
        5., mag,
        out=np.zeros_like(mag),
        where=mag > 1e-10,
    )

    result = []

    for sign in (1, -1):
        shift = np.zeros((len(x), 3))
        shift[:, 0] = sign*step
        y = x+shift[:, None, :]

        ok = (
            (mag > 1e-10)
            & (y[:, :, 0] >= a.LOW[j]).all(1)
            & (y[:, :, 0] <= a.HIGH[j]).all(1)
        )

        delta = decode(y, j)-base
        np.testing.assert_allclose(
            a.rms(delta)[ok], 5, atol=1e-8
        )
        result.append((delta, ok, shift))

    return result


def evaluate_pair(left, right, combos):
    n = len(left[0][1])
    feasible = np.zeros(n, bool)
    hit = np.zeros(n, bool)
    best = np.full(n, np.inf)
    peak = np.full(n, np.nan)
    shift = np.zeros((n, 2, 3))

    for i, j in combos:
        u, ok1, s1 = left[i]
        v, ok2, s2 = right[j]

        feasible |= ok1 & ok2
        residual = a.rms(u+v)
        maximum = np.max(np.abs(u+v), axis=1)

        strict = (
            ok1 & ok2
            & (residual <= 2)
            & (maximum <= 10)
        )
        improve = strict & (residual < best)
        hit |= strict

        best[improve] = residual[improve]
        peak[improve] = maximum[improve]
        shift[improve, 0] = s1[improve]
        shift[improve, 1] = s2[improve]

    return feasible, hit, best, peak, shift


def main(out, ids):
    expected, reference = select()
    np.testing.assert_array_equal(expected, ids)

    out.mkdir(parents=True, exist_ok=False)
    rows, witnesses = [], []

    for k, eid in enumerate(ids):
        with np.load(a.archive(eid), allow_pickle=False) as z:
            assert z["ecg_id"].item() == eid
            assert z["sampling_hz"].item() == 360
            assert z["converged"].all()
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
            x = z["tensor"].transpose(
                0, 3, 1, 2
            ).reshape(-1, 5, 2, 3)

            assert len(x) == 12*beats
            assert np.isfinite(x).all()

        amp = {
            j: amplitude(x[:, j], j)
            for j in (1, 2, 3)
        }
        geo = {
            j: geometry(x[:, j], j)
            for j in (1, 2, 3)
        }

        for i, j in PAIRS:
            name = a.g.WAVES[i]+a.g.WAVES[j]

            # Matched G4-B amplitude-only control.
            f, h, *_ = evaluate_pair(
                amp[i], amp[j],
                [(0, 0), (0, 1), (1, 0), (1, 1)],
            )

            ref = reference[k, a.PAIRS.index((i, j))]
            np.testing.assert_array_equal(
                [len(x), f.sum(), h.sum()],
                ref[[0, 1, 3]],
            )

            di, dj, corr = optimal(geo[i], geo[j])
            l = [
                finite(x[:, i], i, di),
                finite(x[:, i], i, -di),
            ]
            r = [
                finite(x[:, j], j, dj),
                finite(x[:, j], j, -dj),
            ]

            ff, hh, err, pk, shift = evaluate_pair(
                l, r, [(0, 0), (1, 1)]
            )

            assert np.all(corr >= 0)
            assert np.all(corr <= 1)

            rows.append([
                eid, name, len(x),
                f.sum(), h.sum(),
                ff.sum(), hh.sum(),
                (h | hh).sum(),
                (hh & ~h).sum(),
                (corr >= .92).sum(),
            ])

            # Preserve reproducible finite cancellation witnesses.
            for m in np.flatnonzero(hh):
                witnesses.append([
                    eid, name,
                    a.g.LEADS[m//beats],
                    m % beats,
                    err[m], pk[m],
                    *shift[m].ravel(),
                ])

        if (k+1) % 16 == 0:
            print("Processed", k+1, "/", len(ids), flush=True)

    columns = [
        "ecg_id", "pair", "total",
        "amp_feasible", "amp_strict",
        "joint_feasible", "joint_strict",
        "union_strict", "new_strict",
        "local_cos_ge_092",
    ]

    result = pd.DataFrame(rows, columns=columns)
    result.to_csv(out/"patient_counts.csv", index=False)

    pd.DataFrame(witnesses, columns=[
        "ecg_id", "pair", "lead", "beat_index",
        "rms_uV", "peak_uV",
        "dw_first", "dm_first", "ds_first",
        "dw_second", "dm_second", "ds_second",
    ]).to_csv(out/"witnesses.csv", index=False)

    table = result.groupby("pair")[columns[2:]].sum()

    print("PASS | Original G4-B amplitude-only counts reproduced")
    print("=== G4-C FINITE CANCELLATION ===")
    print(table.to_string())

    patient = result.groupby("ecg_id")[[
        "amp_strict", "joint_strict",
        "union_strict", "new_strict",
    ]].sum()

    print("=== PATIENTS WITH AT LEAST ONE HIT ===")
    print((patient > 0).sum().to_string())
    print("DONE |", out)


def verify():
    rng = np.random.default_rng(71)
    x = np.zeros((8, 2, 3))

    x[:, :, 0] = rng.uniform(.3, 2, (8, 2))
    x[:, :, 1] = rng.uniform(-40, -20, (8, 2))
    x[:, :, 2] = rng.uniform(5, 15, (8, 2))

    jac = jacobian(x, 1)

    for j in range(3):
        d = np.zeros(3)
        d[j] = 1e-5
        num = (
            decode(x+d, 1)-decode(x-d, 1)
        )/(2e-5)

        np.testing.assert_allclose(
            jac[:, :, j], num,
            rtol=1e-5, atol=1e-5,
        )

    geo = geometry(x, 1)
    di, dj, corr = optimal(geo, geo)
    np.testing.assert_allclose(corr, 1, atol=1e-10)

    np.testing.assert_allclose(
        np.einsum("nij,nj->ni", jac, di+dj),
        0, atol=1e-8,
    )

    np.testing.assert_allclose(
        a.rms(np.einsum("nij,nj->ni", jac, di)),
        5, atol=1e-7,
    )

    for d in (di, -di):
        delta, ok, shift = finite(x, 1, d)
        assert ok.any()
        np.testing.assert_allclose(
            a.rms(delta)[ok], 5, atol=.005
        )

    print("PASS | Analytic derivatives, principal directions and finite target")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        verify()
        main(
            Path(sys.argv[1]),
            np.array(sys.argv[2:], dtype=int),
        )
    else:
        ids, _ = select()
        out = Path("results/joint_geometry")

        record = run(
            root=Path.cwd(),
            command=[
                sys.executable, "-B", "-u",
                "-m", __spec__.name,
                str(out), *map(str, ids),
            ],
            inputs=[
                REFERENCE, b.PILOT,
                a.META, a.DB,
                *map(a.archive, ids),
            ],
            outputs=[out],
            manifest_dir="results/_provenance",
            seeds=[
                a.SEED, a.SEED+1,
                b.SEED, b.SEED+1, 71,
            ],
        )

        if record["status"] != "completed":
            raise SystemExit(1)
