"""G4-B: independent development-patient replication of G4-A."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.optimization import g4a_cross_wave as p
from reproducibility.provenance import run

PILOT = Path(
    'results/cross_wave_geometry/counts.npz'
)

ROOT = Path("results/g4b_cross_wave_confirmation_v1")

N, SEED, DRAWS = 2048, 20261227, 10000

PAIRS = [
    p.g.WAVES[i]+p.g.WAVES[j]
    for i,j in p.PAIRS
]

PRIMARY = [
    PAIRS.index("QR"),
    PAIRS.index("RS"),
]


def select():

    with np.load(PILOT,allow_pickle=False) as z:
        pilot = z["ecg_id"]
        prior = z["counts"]

    np.testing.assert_array_equal(
        pilot,p.select()
    )

    assert prior.shape == (128,10,5)

    assert int(
        (prior[:,:,3]>0).any(axis=1).sum()
    ) == 49

    assert prior[:,:,3].sum(axis=0).tolist() == [
        0,0,0,0,54,0,0,57,0,0
    ]

    meta = pd.read_csv(
        p.META,
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
            "split",
        ],
    )

    meta = meta[
        meta.split.isin(["train","validation"])
    ].set_index("ecg_id").sort_index()

    old = set(meta.loc[pilot,"patient_id"])

    assert len(old) == 128

    dev = meta[
        meta.strat_fold.between(1,7)
        & ~meta.patient_id.isin(old)
    ]

    sample = dev.sample(
        frac=1,random_state=SEED
    ).drop_duplicates("patient_id")

    sample = sample.sample(
        n=N,random_state=SEED+1
    )

    assert len(sample) == N
    assert sample.patient_id.is_unique
    assert not (old & set(sample.patient_id))

    return (
        sample.index.to_numpy(),
        sample.patient_id.to_numpy(),
    )


def wilson(k,n):

    # Use the two-sided 95% Wilson interval for patient proportions
    z = 1.959963984540054
    q = k/n

    center = (
        q+z*z/(2*n)
    )/(1+z*z/n)

    half = (
        z*np.sqrt(
            q*(1-q)/n+z*z/(4*n*n)
        )
    )/(1+z*z/n)

    return (
        np.maximum(0,center-half),
        np.minimum(1,center+half),
    )


def summarize(counts,out):

    c = counts[:,:,:4].astype(np.int64)

    assert (c>=0).all()
    assert (c[:,:,3]<=c[:,:,2]).all()
    assert (c[:,:,2]<=c[:,:,1]).all()
    assert (c[:,:,1]<=c[:,:,0]).all()

    n = len(c)

    table = pd.DataFrame(
        c.sum(axis=0),
        columns=[
            "total",
            "feasible",
            "rms2",
            "strict",
        ],
    )

    table.insert(0,"pair",PAIRS)

    # Count each patient once per pair regardless of the number of hits
    k = (c[:,:,3]>0).sum(axis=0)

    lo,hi = wilson(k,n)

    table["strict_pct_feasible"] = (
        100*table.strict
        /table.feasible.replace(0,np.nan)
    )

    table["patients_hit"] = k
    table["patient_pct"] = 100*k/n
    table["patient_CI_low"] = 100*lo
    table["patient_CI_high"] = 100*hi

    table["best_rms_uV"] = np.min(
        counts[:,:,4],axis=0
    )

    table.replace(
        np.inf,np.nan,inplace=True
    )

    table.to_csv(
        out/"pair_summary.csv",index=False
    )

    # Primary endpoint: at least one QR or RS cancellation.
    q = c[:,PRIMARY,:].sum(axis=1)

    h = q[:,3]>0

    k = int(h.sum())
    lo,hi = wilson(k,n)

    rng = np.random.default_rng(SEED+2)

    draws = []

    # Preserve the dependence of beats and leads within patients.
    for start in range(0,DRAWS,64):

        ix = rng.integers(
            0,n,
            size=(min(64,DRAWS-start),n),
        )

        # Pool counts before computing rates over feasible and total attempts
        totals = q[ix].sum(axis=1)

        draws.append(np.divide(
            totals[:,3,None],
            totals[:,[1,0]],
            out=np.full((len(ix),2),np.nan),
            where=totals[:,[1,0]]>0,
        ))

    draws = np.concatenate(draws)

    rows = [
        [
            "patients_any_QR_RS",
            k,n,k/n,lo,hi,
            "Wilson 95%",
        ],
    ]

    for j,col in enumerate([1,0]):

        den = q[:,col].sum()
        num = q[:,3].sum()

        ci = (
            np.nanquantile(
                draws[:,j],[.025,.975]
            )
            if den>0 and num>0
            else [np.nan,np.nan]
        )

        name = (
            "strict_per_feasible_QR_RS",
            "strict_per_all_QR_RS",
        )[j]

        rows.append([
            name,
            num,
            den,
            num/den if den else np.nan,
            *ci,
            "Patient bootstrap 95%",
        ])

    primary = pd.DataFrame(
        rows,
        columns=[
            "endpoint",
            "numerator",
            "denominator",
            "rate",
            "lower",
            "upper",
            "method",
        ],
    )

    primary.to_csv(
        out/"primary_endpoints.csv",
        index=False,
    )

    np.savez_compressed(
        out/"bootstrap.npz",rates=draws
    )

    print("=== G4-B LOCKED PRIMARY ENDPOINTS ===")

    print(
        primary.round(6).to_string(index=False)
    )

    print("=== EXPLORATORY PAIR RESULTS ===")

    print(
        table.round(4).to_string(index=False)
    )


def main(out,ids):

    selected,patients = select()

    np.testing.assert_array_equal(
        selected,ids
    )

    assert len(np.unique(patients)) == N

    out.mkdir(parents=True,exist_ok=False)

    z = []

    for j,eid in enumerate(ids,1):

        z.append(p.audit(eid))

        if j%256 == 0 or j==len(ids):

            print(
                "Processed",j,"/",len(ids),
                flush=True,
            )

    counts = np.stack(z)

    np.savez_compressed(
        out/"counts.npz",
        ecg_id=ids,
        patient_id=patients,
        counts=counts,
    )

    print("PASS | Original G4-A patient cohort excluded")

    summarize(counts,out)

    print("DONE |",out)


if __name__=="__main__":

    if len(sys.argv)>1:

        main(
            Path(sys.argv[1]),
            np.array(sys.argv[2:],dtype=int),
        )

    else:

        ids,_ = select()

        out = Path("results/cross_wave_confirmation")

        record = run(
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
                PILOT,
                p.META,
                p.DB,
                *map(p.archive,ids),
            ],
            outputs=[out],
            manifest_dir="results/_provenance",
            seeds=[SEED,SEED+1,SEED+2],
        )

        if record["status"]!="completed":
            raise SystemExit(1)
