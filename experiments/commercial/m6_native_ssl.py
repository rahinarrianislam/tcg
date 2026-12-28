"""M6: paired native GE and frozen TCG SSL benchmarking."""

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
)

from experiments.commercial import m4_native_ge as m4
from reproducibility.provenance import run


R = Path("results")

SSL = R/"ssl_morphology_v1/d87089eb724fc6f9569a/C_ssl_ensemble.npz"

M4 = R/"m4_native_ge_v1/20261226_191717_746520"

M5 = R/"m5_ssl_comparison_v1/20261227_023315_178402"

LABELS = R/"diagnostic_label_audit/recording_label_audit.csv"

DOC = Path("docs/experiments/M6.md")

CLASSES = ["CD","HYP","MI","NORM","STTC"]
RULES = ["strict","extended","full"]

METRICS = [
    "F1","sensitivity","specificity",
    "precision","balanced_accuracy","MCC",
]

SEED = 61228
DRAWS = 10000


def divide(a,b):
    return np.divide(
        a,b,
        out=np.full_like(a,np.nan,dtype=float),
        where=b>0,
    )


def metrics(z):
    """Compute metrics from TP, FP, FN and TN counts."""

    tp,fp,fn,tn = np.moveaxis(z,-1,0)

    sens = divide(tp,tp+fn)
    spec = divide(tn,tn+fp)

    mcc = divide(
        tp*tn-fp*fn,
        np.sqrt(
            (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
        ),
    )

    return np.stack([
        divide(2*tp,2*tp+fp+fn),
        sens,
        spec,
        divide(tp,tp+fp),
        (sens+spec)/2,
        mcc,
    ],axis=-1)


def load():

    with np.load(SSL,allow_pickle=False) as z:

        ids = z["ecg_id"]
        pid = z["patient_id"]
        y = z["actual"]
        e = z["eligible"].astype(bool)
        p = z["probabilities"].astype(float)

        np.testing.assert_array_equal(
            z["classes"],CLASSES
        )

        np.testing.assert_array_equal(
            z["seeds"],np.arange(42,47)
        )

        np.testing.assert_allclose(
            z["seed_probabilities"].mean(0),
            p,atol=2e-6,rtol=2e-6
        )

    assert len(ids)==len(np.unique(ids))==2146
    assert len(np.unique(pid))==1917
    assert np.isfinite(pid).all()
    assert np.isfinite(p).all()
    assert np.all((p>=0)&(p<=1))
    assert np.isin(y[e],[0,1]).all()

    y = np.where(e,y,0).astype(bool)

    audit = pd.read_csv(
        m4.AUDIT,keep_default_na=False
    ).set_index("ecg_id")

    assert audit.index.is_unique
    assert len(audit)==len(ids)

    audit = audit.loc[ids]

    np.testing.assert_array_equal(
        audit.patient_id.to_numpy(),pid
    )

    labels = pd.read_csv(
        LABELS,keep_default_na=False,
        usecols=[
            "ecg_id","patient_id",
            "strat_fold","positive_hyp_codes"
        ],
    ).set_index("ecg_id")

    assert labels.index.is_unique

    labels = labels.loc[ids]

    np.testing.assert_array_equal(
        labels.patient_id.to_numpy(),pid
    )

    assert labels.strat_fold.eq(9).all()

    np.testing.assert_array_equal(
        labels.positive_hyp_codes.ne("").to_numpy(),
        y[:,1],
    )

    print("PASS | Cohort, identities and five-seed ensemble")
    print("ECGs:",len(ids),"Patients:",len(np.unique(pid)))

    return ids,pid,y,e,p,audit,labels


def mapping(audit):
    """Reproduce M4 mapping rules without changing diagnoses."""

    bucket = audit.mapping_bucket

    definite = m4.membership(
        audit.ge_definite_disease_classes
    )

    uncertain = m4.membership(
        audit.ge_uncertain_disease_classes
    )

    strict = bucket.isin([
        "one definite disease class",
        "multiple definite disease classes",
        "explicit normal",
    ]).to_numpy()

    otherwise = bucket.eq("otherwise normal").to_numpy()

    extended = strict|otherwise

    selected = np.stack([
        strict,extended,np.ones(len(audit),bool)
    ],axis=1)

    np.testing.assert_array_equal(
        selected.sum(0),[1645,1880,2146]
    )

    first = definite.copy()
    first[:,3] = bucket.eq("explicit normal").to_numpy()

    second = first.copy()
    second[otherwise,3] = True

    third = second|uncertain
    third[:,3] &= ~third[:,[0,1,2,4]].any(1)

    ge = np.stack([first,second,third],axis=1)

    return selected,ge


def ranking(y,e,p,out):
    """Reproduce M5 and quantify each class's macro contribution."""

    old = pd.read_csv(M5/"classification.csv")

    rows = []

    for j,label in enumerate(CLASSES):

        use = e[:,j]
        truth = y[use,j]
        score = p[use,j]

        actual = np.array([
            roc_auc_score(truth,score),
            average_precision_score(truth,score),
        ])

        saved = old[
            (old.model=="C_ssl")&
            (old["class"]==label)
        ]

        assert len(saved)==1

        np.testing.assert_allclose(
            actual,
            saved[["AUROC","AP"]].to_numpy()[0],
            atol=2e-6,rtol=0,
        )

        for model in ["GE_12SL_all","Glasgow_all"]:

            other = old[
                (old.model==model)&
                (old["class"]==label)
            ]

            assert len(other)==1

            for k,metric in enumerate(["AUROC","AP"]):

                ref = float(other.iloc[0][metric])
                diff = actual[k]-ref

                rows.append([
                    model,label,metric,
                    actual[k],ref,diff,
                    diff/len(CLASSES),
                ])

    d = pd.DataFrame(rows,columns=[
        "reference","class","metric",
        "SSL","commercial_features",
        "difference","macro_contribution"
    ])

    d.to_csv(out/"ranking_decomposition.csv",index=False)

    print("\n=== M6-E | MACRO AUROC DECOMPOSITION ===")

    print(
        d[d.metric=="AUROC"]
        .round(6).to_string(index=False)
    )

    print("\n=== M6-E | MACRO AP DECOMPOSITION ===")

    print(
        d[d.metric=="AP"]
        .round(6).to_string(index=False)
    )

    old_pairs = pd.read_csv(M5/"paired_comparisons.csv")

    for (model,metric),g in d.groupby(["reference","metric"]):

        r = old_pairs[
            (old_pairs.reference==model)&
            (old_pairs.metric=="macro_"+metric)
        ]

        assert len(r)==1

        np.testing.assert_allclose(
            g.macro_contribution.sum(),
            r.iloc[0].difference,
            atol=2e-6,rtol=0,
        )

    print("PASS | M5 rankings and macro differences reproduced")


def subtype(labels,y,e,selected,ge,tcg,out):

    codes = [
        set(c.split("|"))-{""}
        for c in labels.positive_hyp_codes
    ]

    lvh = np.array(["LVH" in v for v in codes])

    positive = y[:,1]&e[:,1]

    groups = {
        "ALL_HYP":positive,
        "LVH_any":positive&lvh,
        "non_LVH":positive&~lvh,
    }

    for code in [
        "LVH","RVH","LAO/LAE","RAO/RAE","SEHYP"
    ]:
        groups[code+"_only"] = positive & np.array([
            v=={code} for v in codes
        ])

    assert groups["ALL_HYP"].sum()==268
    assert groups["LVH_any"].sum()==210
    assert groups["non_LVH"].sum()==58

    rows = []

    for i,rule in enumerate(RULES):

        for name,g in groups.items():

            m = selected[:,i]&g
            n = int(m.sum())

            if not n:
                continue

            x = ge[m,i,1]
            z = tcg[m,1]

            rows.append([
                rule,name,n,
                int(x.sum()),int(z.sum()),
                int((z&~x).sum()),
                int((x&~z).sum()),
                x.mean(),z.mean(),
                z.mean()-x.mean(),
            ])

    table = pd.DataFrame(rows,columns=[
        "rule","group","n",
        "GE_TP","SSL_TP","SSL_only","GE_only",
        "GE_sensitivity","SSL_sensitivity","delta"
    ])

    table.to_csv(out/"hyp_subtypes.csv",index=False)

    print("\n=== M6-D | HYP SUBTYPE DETECTION ===")
    print(table.round(5).to_string(index=False))


def contrast(z):
    """Return SSL minus GE with common patient resampling."""

    score = metrics(z)

    diff = score[...,1,:,:]-score[...,0,:,:]

    return np.concatenate([
        diff,
        diff.mean(axis=-2,keepdims=True)
    ],axis=-2)


def bootstrap(z,out):

    rng = np.random.default_rng(SEED)

    n = len(z)
    point = contrast(z.sum(0))

    draws = []

    for start in range(0,DRAWS,100):

        w = rng.multinomial(
            n,np.full(n,1/n),size=100
        ).astype(float)

        counts = (
            w@z.reshape(n,-1)
        ).reshape(100,*z.shape[1:])

        draws.append(contrast(counts))

        if (start+100)%2000==0:
            print("Bootstrap",start+100,"/",DRAWS)

    draws = np.concatenate(draws)

    finite = np.isfinite(draws).all(0)&np.isfinite(point)

    sd = np.nanstd(draws,axis=0,ddof=1)

    valid = finite&(sd>1e-12)

    assert valid.any()

    standardized = (
        draws[:,valid]-point[valid]
    )/sd[valid]

    critical = np.quantile(
        np.abs(standardized).max(axis=1),.95
    )

    lo = np.where(valid,point-critical*sd,np.nan)
    hi = np.where(valid,point+critical*sd,np.nan)

    rows = []

    for i,rule in enumerate(RULES):
        for j,label in enumerate(CLASSES+["MACRO"]):
            for k,metric in enumerate(METRICS):

                lower = lo[i,j,k]
                upper = hi[i,j,k]

                outcome = (
                    "undefined" if not valid[i,j,k]
                    else "SSL" if lower>0
                    else "GE" if upper<0
                    else "unclear"
                )

                rows.append([
                    rule,label,metric,
                    point[i,j,k],lower,upper,outcome
                ])

    table = pd.DataFrame(rows,columns=[
        "rule","class","metric",
        "difference","adjusted_lower",
        "adjusted_upper","favored"
    ])

    table.to_csv(out/"paired_comparisons.csv",index=False)

    np.savez_compressed(
        out/"bootstrap.npz",
        differences=draws,
        classes=CLASSES+["MACRO"],
        rules=RULES,
        metrics=METRICS,
        critical=critical,
    )

    print("\n=== M6 | ADJUSTED PAIRED INTERVALS ===")

    show = (
        table["class"].isin(["MACRO","HYP"])
        | (
            (table.rule=="strict")
            &(table.metric=="F1")
        )
    )

    print(table[show].round(6).to_string(index=False))

    print("\n=== ADJUSTED OUTCOME COUNTS ===")
    print(table.favored.value_counts().to_string())

    print("Simultaneous critical value:",round(critical,5))


def worker(out):

    out.mkdir(parents=True,exist_ok=False)

    ids,pid,y,e,p,audit,labels = load()

    selected,ge = mapping(audit)

    tcg = p>=.5

    predictions = np.stack([
        ge,
        np.repeat(tcg[:,None,:],3,axis=1)
    ],axis=2)

    valid = (
        selected[:,:,None,None]
        &e[:,None,None,:]
    )

    _,idx = np.unique(pid,return_inverse=True)

    z = m4.counts(
        y[:,None,None,:],
        valid,predictions,idx
    )

    assert z.shape==(1917,3,2,5,4)

    total = z.sum(0)
    values = metrics(total)

    saved = pd.read_csv(M4/"per_class_results.csv")

    rows = []

    for i,rule in enumerate(RULES):

        for j,system in enumerate(["GE_12SL_native","TCG_SSL"]):

            for k,label in enumerate(CLASSES):

                use = selected[:,i]&e[:,k]
                truth = y[use,k]
                pred = predictions[use,i,j,k]

                tp,fp,fn,tn = total[i,j,k].astype(int)

                assert tp+fp+fn+tn==use.sum()

                np.testing.assert_allclose(
                    values[i,j,k,0],
                    f1_score(truth,pred,zero_division=0),
                    atol=1e-12,
                )

                if np.isfinite(values[i,j,k,5]):
                    np.testing.assert_allclose(
                        values[i,j,k,5],
                        matthews_corrcoef(truth,pred),
                        atol=1e-12,
                    )

                if j==0:

                    ref = saved[
                        (saved.rule==rule)&
                        (saved.system==system)&
                        (saved["class"]==label)
                    ]

                    assert len(ref)==1

                    np.testing.assert_array_equal(
                        ref[["TP","FP","FN","TN"]].to_numpy()[0],
                        [tp,fp,fn,tn],
                    )

                rows.append([
                    rule,system,label,
                    int(use.sum()),int(truth.sum()),
                    tp,fp,fn,tn,*values[i,j,k]
                ])

    result = pd.DataFrame(rows,columns=[
        "rule","system","class","eligible","positive",
        "TP","FP","FN","TN",*METRICS,
    ])

    result.to_csv(out/"per_class.csv",index=False)

    macro = result.groupby(
        ["rule","system"],sort=False
    )[METRICS].agg(lambda v:v.mean(skipna=False))

    macro.to_csv(out/"macro.csv")

    print("PASS | All 15 native GE confusion tables reproduced")
    print("PASS | Independent sklearn F1 and MCC checks")

    ranking(y,e,p,out)

    print("\n=== M6-B/C | NATIVE MACRO RESULTS ===")
    print(macro.round(6).to_string())

    print("\n=== STRICT CLASSWISE RESULTS ===")

    print(
        result[result.rule=="strict"]
        .round(5).to_string(index=False)
    )

    subtype(labels,y,e,selected,ge,tcg,out)

    np.savez_compressed(
        out/"matched_predictions.npz",
        ecg_id=ids,patient_id=pid,
        actual=y,eligible=e,probabilities=p,
        native_ge=ge,selected=selected,
        classes=CLASSES,rules=RULES,
    )

    bootstrap(z,out)

    print("PASS | Original frozen predictions unchanged")
    print("PASS | No training or threshold optimization")
    print("PASS | Fold 10 excluded")
    print("DONE |",out)


if __name__=="__main__":

    if len(sys.argv)==2:
        worker(Path(sys.argv[1]))

    else:

        out = R/"m6_native_ssl_v1"/datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        inputs = [
            SSL,m4.AUDIT,LABELS,DOC,
            M4/"per_class_results.csv",
            M5/"classification.csv",
            M5/"paired_comparisons.csv",
        ]

        rec = run(
            Path.cwd(),
            [sys.executable,"-B","-u","-m",__spec__.name,str(out)],
            inputs,[out],"results/_provenance",
            seeds=[42,43,44,45,46,SEED],
        )

        if rec["status"]!="completed":
            raise SystemExit(1)
