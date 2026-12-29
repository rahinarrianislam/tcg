"""G4-A: bounded common-weight changes across pairs of named waves."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from experiments.optimization import g3_moment_degeneracy as g


META = Path("results/commercial/matched_cohort.csv")
DB = Path("ptb-xl/1.0.3/ptbxl_database.csv")

PAIRS = list(itertools.combinations(range(5), 2))

SIGNS = np.array([1,-1,1,-1,1])

LOW = np.array([0,0,0,0,-6.])
HIGH = np.array([b[-1] for b in g.BOUNDS])

SEED, N = 42, 128


def select():
    # Restrict sampling to unique development patients.
    cols = ["ecg_id","patient_id","strat_fold"]

    a = pd.read_csv(
        META, usecols=cols+["split"]
    )

    a = a[
        a.split.isin(["train","validation"])
    ].set_index("ecg_id").sort_index()

    b = pd.read_csv(
        DB, usecols=cols
    ).set_index("ecg_id")

    assert len(a)==19228
    assert a.index.is_unique and b.index.is_unique

    np.testing.assert_array_equal(
        a[cols[1:]],
        b.loc[a.index,cols[1:]],
    )

    assert b.patient_id.notna().all()

    assert (
        b.groupby("patient_id")
        .strat_fold.nunique().max()==1
    )

    dev = a[a.strat_fold.between(1,7)]
    assert len(dev)==14953

    sample = dev.sample(
        frac=1,random_state=SEED
    ).drop_duplicates("patient_id")

    return sample.sample(
        n=N,random_state=SEED+1
    ).index.to_numpy()


def archive(eid):
    return g.SRC / f"tcg12_{eid}.npz"


def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def compare(x):

    w,m,s = x.transpose(3,0,1,2)

    assert (s>0).all()
    assert np.isfinite(x).all()

    assert (w>=LOW[:,None]-1e-10).all()
    assert (w<=HIGH[:,None]+1e-10).all()

    # Exact CDF basis for common-weight displacements.
    f = ndtr(
        (g.T-m[...,None])/s[...,None]
    )

    # Use the complementary CDF for both T-wave components
    f[:,4] = 1-f[:,4]

    basis = (
        1000*SIGNS[None,:,None]
        *(f[:,:,0]-f[:,:,1])
    )

    norm = rms(basis)

    # Match individual waveform changes at 5 microvolts RMS.
    step = np.divide(
        5.,
        norm,
        out=np.zeros_like(norm),
        where=norm>1e-10,
    )

    # Check both amplitude bounds for each direction of the shared shift
    up = (
        (step>0)
        & (w.max(axis=2)+step<=HIGH)
    )

    down = (
        (step>0)
        & (w.min(axis=2)-step>=LOW)
    )

    d = step[...,None]*basis

    np.testing.assert_allclose(
        rms(d)[up|down],
        5.,
        atol=1e-8,
    )

    rows = []

    for i,j in PAIRS:

        # Check all feasible displacement sign combinations.
        same = (
            (up[:,i]&up[:,j])
            | (down[:,i]&down[:,j])
        )

        opposite = (
            (up[:,i]&down[:,j])
            | (down[:,i]&up[:,j])
        )

        plus = d[:,i]+d[:,j]
        minus = d[:,i]-d[:,j]

        a,b = rms(plus),rms(minus)

        # Require the combined change to stay within 2 µV RMS
        hit = (
            (same & (a<=2))
            | (opposite & (b<=2))
        )

        # Also cap the peak absolute change at 10 µV
        strict = (
            (
                same
                & (a<=2)
                & (np.max(abs(plus),axis=1)<=10)
            )
            |
            (
                opposite
                & (b<=2)
                & (np.max(abs(minus),axis=1)<=10)
            )
        )

        # Exclude infeasible sign combinations from the minimum
        best = np.minimum(
            np.where(same,a,np.inf),
            np.where(opposite,b,np.inf),
        )

        rows.append([
            len(x),
            (same|opposite).sum(),
            hit.sum(),
            strict.sum(),
            best.min(),
        ])

    return np.asarray(rows)


def audit(eid):

    with np.load(
        archive(eid),allow_pickle=False
    ) as z:

        assert z["ecg_id"].item()==eid
        assert z["sampling_hz"].item()==360

        assert tuple(
            str(k).upper() for k in z["leads"]
        )==tuple(
            k.upper() for k in g.LEADS
        )

        assert tuple(z["fields"])==(
            "weight_mV",
            "midpoint_ms",
            "spread_ms",
        )

        assert tuple(z["components"])==tuple(
            k+t for k in g.WAVES for t in "+-"
        )

        x = z["tensor"].astype(float)

        assert x.shape==(
            12,10,3,len(z["qrs_samples"])
        )

        assert x.shape[-1]>0

        assert z["converged"].shape==(
            12,x.shape[-1]
        )

        assert z["converged"].all()

    return compare(
        x.transpose(0,3,1,2).reshape(-1,5,2,3)
    )


def main(out, ids):

    np.testing.assert_array_equal(
        ids,select()
    )

    out.mkdir(parents=True,exist_ok=False)

    print("=== G4-A CROSS-WAVE CANCELLATION ===")
    print("Patients:",len(ids))
    print("Development folds: 1-7")
    print("Individual displacement: 5 uV RMS")
    print("Combined tolerance: 2 uV RMS")
    print("Peak tolerance: 10 uV")

    counts = np.stack([
        audit(i) for i in ids
    ])

    table = pd.DataFrame(
        counts[:,:,:4].sum(axis=0).astype(int),
        columns=[
            "total",
            "feasible",
            "rms2",
            "strict",
        ],
    )

    table.insert(
        0,
        "pair",
        [
            g.WAVES[i]+g.WAVES[j]
            for i,j in PAIRS
        ],
    )

    table["best_rms_uV"] = np.min(
        counts[:,:,4],axis=0
    )

    table.replace(
        np.inf,np.nan,inplace=True
    )

    table["patients_hit"] = (
        counts[:,:,3]>0
    ).sum(axis=0)

    table["strict_pct_feasible"] = (
        100*table.strict
        /table.feasible.replace(0,np.nan)
    )

    np.savez_compressed(
        out/"counts.npz",
        ecg_id=ids,
        counts=counts,
    )

    table.to_csv(
        out/"summary.csv",index=False
    )

    print(table.round(4).to_string(index=False))

    print(
        "Patients with >=1 strict hit:",
        (counts[:,:,3]>0).any(axis=1).sum(),
        "/",
        len(ids),
    )

    print("PASS | Original archives unchanged")
    print("DONE |",out)


if __name__=="__main__":

    if len(sys.argv)>1:

        main(
            Path(sys.argv[1]),
            np.array(sys.argv[2:],dtype=int),
        )

    else:

        from datetime import datetime
        from reproducibility.provenance import run

        ids=select()

        out = Path("results/cross_wave_geometry")

        record=run(
            root=Path.cwd(),
            command=[
                sys.executable,
                "-B",
                "-u",
                "-m",
                __spec__.name,
                str(out),
                *map(str,ids),
            ],
            inputs=[
                META,
                DB,
                *map(archive,ids),
            ],
            outputs=[out],
            manifest_dir="results/_provenance",
            seeds=[SEED,SEED+1],
        )

        if record["status"]!="completed":
            raise SystemExit(1)
