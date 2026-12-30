import csv
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]
COMP = [a+b for a in "PQRST" for b in "+-"]
FIELDS = ["weight_mV", "midpoint_ms", "spread_ms"]
SIGNS = np.array([1,-1,-1,1,1,-1,-1,1,1,-1])

T = np.arange(-90,198)*1000/360
W = T[(T >= -220) & (T <= -60)]

BEAT = [
    "P_pair_span_mV",
    "P_derivative_centroid_ms",
    "P_derivative_width_ms",
    "P_late_minus_early_mV",
    "preQRS_decoded_span_mV"
]

FEATURES = BEAT + [
    "P_span_MAD_mV",
    "P_shape_coherence",
    "short_RR_P_span_delta_mV"
]


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def eq(a,b):
    np.testing.assert_array_equal(a,b)


def decode(x,t):
    # Input shape: beat, lead, component, field.
    require(x.shape[-2:] == (10,3), "Tensor block shape")
    require(
        np.isfinite(x).all() and np.all(x[...,2] > 0),
        "Invalid CDF spread"
    )

    c = ndtr((t-x[...,1,None])/x[...,2,None])
    c[...,8:,:] = 1-c[...,8:,:]
    c *= (x[...,0]*SIGNS)[...,None]

    return c[...,:2,:].sum(-2), c.sum(-2)


def measure(p,full):
    d = np.diff(p,axis=-1)
    e = d*d
    total = e.sum(-1)
    mid = (W[:-1]+W[1:])*.5

    centroid = np.divide(
        (e*mid).sum(-1),
        total,
        out=np.full_like(total,np.nan),
        where=total > 1e-16
    )

    width = np.sqrt(np.divide(
        (e*(mid-centroid[...,None])**2).sum(-1),
        total,
        out=np.full_like(total,np.nan),
        where=total > 1e-16
    ))

    delta = (
        p[...,W >= -100].mean(-1)
        - p[...,W <= -180].mean(-1)
    )

    return np.stack([
        np.ptp(p,axis=-1),
        centroid,
        width,
        delta,
        np.ptp(full,axis=-1)
    ],axis=-1)


def summarize(p,b,rr,obs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        med = np.nanmedian(b,axis=0)

    span = b[...,0]
    mad = np.median(abs(span-med[None,:,0]),axis=0)

    shape = p-p.mean(-1,keepdims=True)
    template = np.median(shape,axis=0)

    den = (
        np.linalg.norm(shape,axis=-1)
        * np.linalg.norm(template,axis=-1)
    )

    cos = np.divide(
        (shape*template).sum(-1),
        den,
        out=np.full_like(den,np.nan),
        where=den > 1e-12
    )

    validcos = np.isfinite(cos).sum(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        coherence = np.nanmedian(cos,axis=0)

    coherence = np.where(
        validcos >= 3,
        np.clip(coherence,-1,1),
        np.nan
    )

    delta = np.full(12,np.nan)

    if obs.sum() >= 3:
        short = obs & (rr < .8*np.median(rr[obs]))
        regular = obs & ~short

        if short.any() and regular.sum() >= 2:
            delta = (
                np.median(span[short],axis=0)
                - np.median(span[regular],axis=0)
            )

    return np.column_stack([med,mad,coherence,delta])


def tests():
    rng = np.random.default_rng(71)

    x = np.zeros((4,12,10,3))
    x[...,0] = rng.uniform(.1,.5,x.shape[:-1])
    x[...,1] = rng.uniform(-200,300,x.shape[:-1])
    x[...,2] = rng.uniform(5,30,x.shape[:-1])

    x[...,0,1] = rng.uniform(-175,-145,(4,12))
    x[...,1,1] = rng.uniform(-125,-95,(4,12))
    x[...,:2,2] = 12

    p,f = decode(x,W)

    ref = (
        x[...,0,0,None]
        * ndtr((W-x[...,0,1,None])/x[...,0,2,None])
        - x[...,1,0,None]
        * ndtr((W-x[...,1,1,None])/x[...,1,2,None])
    )

    np.testing.assert_allclose(p,ref,atol=1e-14)

    b = measure(p,f)

    np.testing.assert_allclose(
        b,measure(p+1.2,f-2.3),
        atol=1e-8,equal_nan=True
    )

    x2 = x.copy()
    x2[...,2:,0] += 3

    np.testing.assert_allclose(
        decode(x2,W)[0],p,atol=1e-14
    )

    result = summarize(
        p,b,
        np.array([np.nan,.4,.9,.8]),
        np.array([0,1,1,1],bool)
    )

    require(
        result.shape == (12,8)
        and np.isfinite(result).all(),
        "Synthetic summary"
    )

    zero = np.zeros_like(p)

    require(
        np.isnan(measure(zero,zero)[...,1:3]).all(),
        "Zero-energy mask"
    )

    print("PASS | P-pair equation, component isolation, offset invariance, missingness")


def main(out):
    root = Path.cwd()

    regpath = root / (
        "results/u8d_inventory_v1/"
        "20261229_010507_230280/registry.csv"
    )

    tp = root / (
        "results/u9b_timing_v1/"
        "20261229_011822_773824/timing_features.npz"
    )

    qp = Path.home()/"tcg-runs/r2c3e1.CxSDbG/qrs.npz"

    before = {str(p):sha(p) for p in (regpath,tp,qp)}

    require(
        before[str(tp)] ==
        "28a71ebe99db613d656093e357070296757acf084549f1d8ec4b0c3dafcfa5e1",
        "Timing hash"
    )

    require(
        before[str(qp)] ==
        "fce87c17565468f31feeabcb854a804979414f4bc644fbdc4b2091beeefca972",
        "QRS hash"
    )

    t,q = load(tp),load(qp)
    ids = t["ecg_id"]
    folds = t["fold"]
    off = t["offsets"]

    for k in ("ecg_id","fold","offsets","qrs_samples"):
        eq(t[k],q[k])

    eq(
        np.char.upper(q["leads"].astype(str)),
        np.char.upper(LEADS)
    )

    eq(
        q["features"].astype(str),
        ["QRS_span_mV","QRS_rms_mV"]
    )

    require(
        len(ids) == 17412
        and len(np.unique(ids)) == len(ids)
        and len(off) == len(ids)+1
        and off[0] == 0
        and np.all(np.diff(off) > 0)
        and int(off[-1]) == 197012
        and np.all(np.isin(folds,np.arange(1,9))),
        "Locked cohort"
    )

    require(
        np.sum(folds <= 7) == 15239
        and np.sum(folds == 8) == 2173,
        "Split counts"
    )

    require(
        set(t["patient_id"][folds <= 7]).isdisjoint(
            t["patient_id"][folds == 8]
        ),
        "Patient crossover"
    )

    require(
        q["values_mV"].shape == (197012,12,2),
        "QRS shape"
    )

    reg = pd.read_csv(regpath).set_index("ecg_id")

    require(reg.index.is_unique,"Duplicate registry IDs")
    reg = reg.loc[ids]

    eq(reg["patient_id"].to_numpy(),t["patient_id"])
    eq(reg["strat_fold"].to_numpy(),folds)
    eq(reg["beats"].to_numpy(),np.diff(off))

    require(
        reg["archive"].notna().all()
        and reg["sha256"].notna().all(),
        "Missing registry archives"
    )

    prev = np.flatnonzero(
        t["feature_names"].astype(str) == "previous_rr_s"
    ).item()

    rr = t["physical"][:,prev]
    observed = t["observed"][:,prev].astype(bool)

    bval = np.empty((197012,12,5),np.float32)
    rval = np.empty((17412,12,8),np.float32)

    rng = np.random.default_rng(20270107)
    audit = set(rng.choice(len(ids),64,replace=False))

    maxerr = 0.
    checks = 0

    qwindow = (T >= -60) & (T <= 80)
    reference = (T >= -80) & (T < -60)

    for i,(eid,row) in enumerate(reg.iterrows()):
        a,b = map(int,off[i:i+2])

        path = Path(str(row.archive)).expanduser()
        if not path.is_absolute():
            path = root/path

        require(sha(path) == str(row.sha256),f"Source hash {eid}")

        with np.load(path,allow_pickle=False) as z:
            name = "ecg_id" if "ecg_id" in z.files else "record_id"

            require(int(z[name].item()) == eid,f"Recording ID {eid}")
            eq(z["qrs_samples"],t["qrs_samples"][a:b])

            leads = np.char.upper(z["leads"].astype(str))

            require(
                len(leads) == 12
                and set(leads) == set(np.char.upper(LEADS)),
                "Lead inventory"
            )

            components = (
                "components" if "components" in z.files
                else "component_names"
            )

            fields = (
                "fields" if "fields" in z.files
                else "field_names"
            )

            eq(z[components].astype(str),COMP)
            eq(z[fields].astype(str),FIELDS)

            if "sampling_hz" in z.files:
                require(float(z["sampling_hz"].item()) == 360,"Sampling rate")

            ten = z["tensor"]

            require(
                ten.shape == (12,10,3,b-a),
                f"Tensor shape {eid}"
            )

            order = [
                np.flatnonzero(leads == lead.upper()).item()
                for lead in LEADS
            ]

            x = ten[order].transpose(3,0,1,2).astype(np.float64)

        p,full = decode(x,W)
        bv = measure(p,full)
        bval[a:b] = bv

        require(
            not observed[a:b][0]
            and np.isfinite(rr[a:b][observed[a:b]]).all()
            and np.all(rr[a:b][observed[a:b]] > 0),
            "RR alignment"
        )

        rval[i] = summarize(
            p,bv,rr[a:b],observed[a:b]
        )

        # Reproduce existing QRS measurements independently.
        if i in audit:
            _,wave = decode(x,T[qwindow | reference])
            times = T[qwindow | reference]

            wq = wave[...,times >= -60]
            wref = wave[...,times < -60].mean(
                -1,keepdims=True
            )

            qq = np.stack([
                np.ptp(wq,axis=-1),
                np.sqrt(np.mean((wq-wref)**2,axis=-1))
            ],axis=-1)

            expected = q["values_mV"][a:b]

            np.testing.assert_allclose(
                qq,expected,rtol=2e-5,atol=2e-6
            )

            maxerr = max(
                maxerr,float(np.max(abs(qq-expected)))
            )

            checks += qq.size

        if (i+1)%1000 == 0 or i+1 == len(ids):
            print("Encoded",i+1,"/",len(ids),flush=True)

    require(
        not np.isinf(bval).any()
        and not np.isinf(rval).any(),
        "Infinite measurements"
    )

    require(
        np.isfinite(rval[...,[0,3,4,5]]).all(),
        "Required span summaries"
    )

    print("PASS | Frozen QRS decoder reference",checks,
          "values; maximum error mV",maxerr)

    print("PASS | Recording IDs, QRS anchors, source hashes and patient isolation")

    with (out/"availability.csv").open("w",newline="") as f:
        w = csv.writer(f)

        w.writerow([
            "split","lead","feature","available",
            "median","p05","p95"
        ])

        for split,sel in (
            ("train",folds <= 7),
            ("development",folds == 8)
        ):
            for j,lead in enumerate(LEADS):
                for k,feature in enumerate(FEATURES):
                    v = rval[sel,j,k]
                    v = v[np.isfinite(v)]

                    require(
                        len(v) > 0,
                        f"No support: {split} {lead} {feature}"
                    )

                    w.writerow([
                        split,lead,feature,len(v),
                        *np.quantile(v,[.5,.05,.95])
                    ])

            print(split,"availability",dict(zip(
                FEATURES,
                np.round(np.isfinite(rval[sel]).mean((0,1)),4)
            )))

    archive = out/"atrial.npz"

    np.savez_compressed(
        archive,
        ecg_id=ids,
        patient_id=t["patient_id"],
        fold=folds,
        offsets=off,
        qrs_samples=t["qrs_samples"],
        leads=LEADS,
        beat_features=BEAT,
        features=FEATURES,
        beat_values=bval,
        record_values=rval
    )

    require(
        before == {k:sha(k) for k in before},
        "Source modified"
    )

    (out/"atrial_manifest.json").write_text(
        json.dumps(dict(
            status="development_observable_features",
            inputs=before,
            output_sha256=sha(archive),
            features=FEATURES,
            window_ms=[-220,-60],
            reference_qrs_checks=checks
        ),indent=2)+"\n"
    )

    print("PASS | No diagnostic targets used")
    print("PASS | No held-out tensors opened")
    print("SHA256",sha(archive))
    print("DONE |",archive)


if __name__ == "__main__":
    tests()

    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
