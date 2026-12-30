import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

PILOT = Path.home()/"tcg-runs/u12ab.1MLts2"
REP = Path.home()/"tcg-runs/u12c.BGbalJ"

LEADS = [
    "I","II","III","aVR","aVL","aVF",
    "V1","V2","V3","V4","V5","V6"
]

ARMS = [
    "frozen",
    "full",
    "mask_only",
    "values_only",
    "no_short_rr",
    "zero"
]

REFS = ["zero","train_donor"]


def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def load(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def exact(v):
    require(v.shape[0] == 256,"Coalition cardinality")

    result = np.zeros(
        v.shape[1:-1] + (8,v.shape[-1]),
        np.float64
    )

    for j in range(8):
        bit = 1 << j

        for m in range(256):
            if m & bit:
                continue

            w = 1/(8*math.comb(7,m.bit_count()))

            result[...,j,:] += w*(v[m|bit]-v[m])

    np.testing.assert_allclose(
        result.sum(-2),
        v[-1]-v[0],
        atol=1e-10,
        rtol=1e-9
    )

    return result


def tests():
    bits = (
        (np.arange(256)[:,None] >> np.arange(8)) & 1
    ).astype(float)

    coef = np.arange(1,9,dtype=float)
    v = (bits@coef)[:,None,None]

    np.testing.assert_allclose(
        exact(v)[0,:,0],
        coef,
        atol=1e-12
    )

    v = (bits[:,0]*bits[:,1])[:,None,None]

    np.testing.assert_allclose(
        exact(v)[0,:,0],
        [.5,.5,0,0,0,0,0,0],
        atol=1e-12
    )

    print("PASS | Exact additive and interaction Shapley tests")


def summarize(p,patient,v):
    # Aggregate within patients before averaging.
    _,ix = np.unique(patient[p],return_inverse=True)
    n = np.bincount(ix)

    x = v[p].reshape(p.sum(),-1)

    sums = np.zeros(
        (len(n),x.shape[1]),
        np.float64
    )

    np.add.at(sums,ix,x)

    return (sums/n[:,None]).mean(0).reshape(v.shape[1:])


def metric(y,s):
    return np.array([
        roc_auc_score(y,s),
        average_precision_score(y,s),
        roc_auc_score(y,s,max_fpr=.01)
    ])


def bootstrap(c,y,patient,scores,out):
    contrasts = [
        ("full","frozen"),
        ("full","mask_only"),
        ("values_only","frozen"),
        ("full","values_only")
    ]

    plans = [c.plan(y,s) for s in scores]

    ids = np.array([
        (ARMS.index(a),ARMS.index(b))
        for a,b in contrasts
    ])

    def evaluate(w):
        v = np.stack([
            c.partial(w,p,.01)
            for p in plans
        ],axis=1)

        return v[:,ids[:,0]]-v[:,ids[:,1]]

    point = evaluate(np.ones((1,len(y))))[0]

    _,ix = np.unique(patient,return_inverse=True)
    n = ix.max()+1

    rng = np.random.default_rng(20270109)
    draws = []

    for i in range(100):
        w = np.stack([
            np.bincount(
                rng.integers(n,size=n),
                minlength=n
            )
            for _ in range(50)
        ])[:,ix]

        draws.append(evaluate(w))

        if (i+1)%20 == 0:
            print("Bootstrap",(i+1)*50,"/5000",flush=True)

    draws = np.concatenate(draws)
    se = draws.std(0,ddof=1)

    z = np.divide(
        draws-point,
        se,
        out=np.zeros_like(draws),
        where=se > 0
    )

    crit = np.quantile(
        np.max(abs(z),axis=1),.95
    )

    lo = point-crit*se
    hi = point+crit*se

    print("\n=== U12-D | PAIRED pAUC01 CONTRASTS ===")

    for (a,b),p,l,h in zip(contrasts,point,lo,hi):
        print(a,"minus",b,*np.round([p,l,h],6))

    np.savez_compressed(
        out/"bootstrap.npz",
        contrasts=contrasts,
        point=point,
        lower=lo,
        upper=hi,
        draws=draws
    )


def main(out):
    import torch

    torch.set_num_threads(2)

    sys.path.insert(0,str(PILOT))

    import u12b as a
    from u12a import sha,FEATURES

    eq = np.testing.assert_array_equal

    am = json.loads(
        (PILOT/"atrial_manifest.json").read_text()
    )

    rm = json.loads(
        (REP/"manifest.json").read_text()
    )

    pm = json.loads(
        (PILOT/"pilot/manifest.json").read_text()
    )

    require(rm["gate"],"AFIB replication gate")

    before = {}

    def checked(path,expected):
        actual = sha(path)

        require(
            actual == expected,
            f"Hash mismatch: {path}"
        )

        before[str(path)] = actual

    checked(
        PILOT/"atrial.npz",
        am["output_sha256"]
    )

    checked(
        REP/"ensemble.npz",
        rm["outputs"]["ensemble.npz"]
    )

    checked(a.SOURCE,pm["source_sha256"])

    require(
        am["output_sha256"] ==
        "bfe1e6250fd3fe0dbd3b0ddabe25c3d627af2a9e6ec285e2c5e59f9e078ea836",
        "Frozen atrial archive"
    )

    for path in (
        PILOT/"atrial_manifest.json",
        PILOT/"pilot/manifest.json",
        REP/"manifest.json",
        PILOT/"u12a.py",
        PILOT/"u12b.py"
    ):
        before[str(path)] = sha(path)

    spec = importlib.util.spec_from_file_location(
        "c1_metric",
        a.SOURCE
    )

    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    c.numerical_tests()

    ens = load(REP/"ensemble.npz")

    require(bool(ens["gate"].item()),"Ensemble gate")

    pairs = ens["member_pairs"]

    eq(pairs,[
        [43,43],
        [42,43],
        [44,44],
        [45,45],
        [46,46]
    ])

    jc = np.flatnonzero(
        ens["codes71"].astype(str) == "AFIB"
    ).item()

    eq(ens["codes"].astype(str),a.CODES)

    y = ens["target71"][:,jc].astype(bool)
    patient = ens["patient_id"]

    eq(
        np.delete(ens["candidate71"],jc,axis=1),
        np.delete(ens["prior_stach_candidate71"],jc,axis=1)
    )

    eq(
        ens["candidate71"][:,jc],
        ens["five_probabilities"][3,:,0]
    )

    require(
        len(y) == 2173 and y.sum() == 152,
        "AFIB development cohort"
    )

    with np.load(
        PILOT/"atrial.npz",
        allow_pickle=False
    ) as z:
        ids = z["ecg_id"]
        folds = z["fold"]
        patients = z["patient_id"]
        v = z["record_values"].astype(np.float64)
        beats = np.diff(z["offsets"])

        eq(z["leads"],LEADS)
        eq(z["features"],FEATURES)

    train = np.flatnonzero(
        np.isin(folds,np.arange(1,8))
    )

    lookup = {int(e):i for i,e in enumerate(ids)}

    require(len(lookup) == len(ids),"Duplicate IDs")

    dev = np.array([
        lookup[int(e)]
        for e in ens["ecg_id"]
    ])

    require(
        len(train) == 15239
        and np.all(folds[dev] == 8),
        "Fold isolation"
    )

    eq(patients[dev],patient)

    require(
        set(patients[train]).isdisjoint(patient),
        "Patient crossover"
    )

    x,center,scale = a.condition(v,train)
    xd = x[dev]

    require(
        xd.shape == (2173,12,8,2),
        "Feature shape"
    )

    # Select distinct patients for the exact explanation subset.
    rng = np.random.default_rng(20270109)

    used = set()
    sample = []

    for label in (True,False):
        selected = []

        for i in rng.permutation(
            np.flatnonzero(y == label)
        ):
            if patient[i] not in used:
                selected.append(i)
                used.add(patient[i])

                if len(selected) == 32:
                    break

        require(
            len(selected) == 32,
            "Distinct-patient subset"
        )

        sample.extend(selected)

    sample = np.array(sample)

    # Training-only donors matched on beat count.
    donors = []

    for i in dev[sample]:
        distance = abs(beats[train]-beats[i])

        donors.append(
            rng.choice(train[distance == distance.min()])
        )

    donors = np.array(donors)

    print(
        "Exact donor beat count fraction",
        np.mean(beats[donors] == beats[dev[sample]])
    )

    refs = [
        np.zeros_like(xd[sample]),
        x[donors]
    ]

    def infer(net,z,terms=False):
        log = []
        evidence = []

        with torch.no_grad():
            for i in range(0,len(z),256):
                pred,t = net(
                    torch.from_numpy(
                        np.ascontiguousarray(z[i:i+256])
                    )
                )

                log.append(pred.numpy())

                if terms:
                    evidence.append(t.numpy())

        return (
            np.concatenate(log),
            np.concatenate(evidence) if terms else None
        )

    scores = np.zeros((len(ARMS),len(y)),np.float64)

    lead_terms = np.zeros((len(y),12),np.float64)
    feature_terms = np.zeros((len(y),8),np.float64)

    lead_deleted = np.zeros_like(lead_terms)
    feature_deleted = np.zeros_like(feature_terms)

    # Endpoints: mean logit correction and ensemble probability.
    coalition = np.zeros(
        (2,256,len(sample),2),
        np.float64
    )

    reference_terms = np.zeros(
        (2,len(sample),8),
        np.float64
    )

    bits = (
        (np.arange(256)[:,None] >> np.arange(8)) & 1
    ).astype(bool)

    for enc,fus in pairs:

        folder = (
            PILOT/"pilot"
            if enc == 43
            else REP/f"member{enc}"
        )

        manifest = pm if enc == 43 else rm

        for name in ("predictions.npz","real_tail.pt"):
            key = (
                name
                if enc == 43
                else f"member{enc}/{name}"
            )

            checked(
                folder/name,
                manifest["outputs"][key]
            )

        z = load(folder/"predictions.npz")

        for k in ("ecg_id","patient_id"):
            eq(z[k],ens[k])

        eq(z["features"],FEATURES)
        eq(z["codes"],a.CODES)
        eq(z["arms"],a.ARMS)
        eq(z["physical"],v[dev])
        eq(z["center"],center)
        eq(z["scale"],scale)
        eq(z["target"][:,0],y)

        model = a.architecture(torch)()

        model.load_state_dict(
            torch.load(
                folder/"real_tail.pt",
                map_location="cpu",
                weights_only=True
            ),
            strict=True
        )

        model.eval()

        delta,t = infer(model,xd,True)
        base = z["member_logits"][0]

        np.testing.assert_allclose(
            base+delta,
            z["member_logits"][3],
            rtol=1e-6,
            atol=2e-6
        )

        np.testing.assert_allclose(
            t,
            z["terms"][2],
            rtol=1e-6,
            atol=2e-6
        )

        np.testing.assert_allclose(
            delta,
            t.sum(-1),
            rtol=1e-6,
            atol=2e-6
        )

        t = t[:,0].reshape(-1,12,8)
        d = delta[:,0]
        b = base[:,0]

        # Separate normalized measurements from missingness indicators.
        variants = [
            None,
            xd,
            xd.copy(),
            xd.copy(),
            xd.copy(),
            np.zeros_like(xd)
        ]

        variants[2][...,0] = 0
        variants[3][...,1] = 0
        variants[4][:,:,7,:] = 0

        for k,w in enumerate(variants):
            offset = (
                0 if w is None
                else d if k == 1
                else infer(model,w)[0][:,0]
            )

            if k == 5:
                np.testing.assert_array_equal(
                    offset,
                    np.zeros_like(d)
                )

            scores[k] += expit(
                b+offset
            ).astype(np.float64)/5

        lead_terms += t.sum(2)/5
        feature_terms += t.sum(1)/5

        # Lead-level occlusion.
        for j in range(12):
            w = xd.copy()
            w[:,j,:,:] = 0

            lead_deleted[:,j] += (
                d-infer(model,w)[0][:,0]
            )/5

        # Feature-level occlusion.
        for j in range(8):
            w = xd.copy()
            w[:,:,j,:] = 0

            feature_deleted[:,j] += (
                d-infer(model,w)[0][:,0]
            )/5

        xs = xd[sample]
        bs = b[sample]

        # Exact enumeration of all 256 feature-group coalitions.
        for r,ref in enumerate(refs):

            _,rt = infer(model,ref,True)

            reference_terms[r] += (
                t[sample].sum(1)
                - rt[:,0].reshape(-1,12,8).sum(1)
            )/5

            for start in range(0,256,8):
                sel = bits[start:start+8,None,None,:,None]

                vblock = np.where(
                    sel,
                    xs[None],
                    ref[None]
                )

                pred,_ = infer(
                    model,
                    vblock.reshape(-1,12,8,2)
                )

                pred = pred[:,0].reshape(
                    -1,len(sample)
                ).astype(np.float64)

                coalition[r,start:start+8,:,0] += pred/5

                coalition[r,start:start+8,:,1] += expit(
                    bs[None]+pred
                )/5

        print(
            "PASS | Member",int(enc),
            "replay, deletion and coalition evaluation",
            flush=True
        )

    np.testing.assert_allclose(
        scores[0],
        ens["five_probabilities"][0,:,0],
        atol=2e-7,
        rtol=1e-6
    )

    np.testing.assert_allclose(
        scores[1],
        ens["candidate71"][:,jc],
        atol=2e-7,
        rtol=1e-6
    )

    np.testing.assert_allclose(
        scores[5],
        scores[0],
        atol=1e-12
    )

    np.testing.assert_allclose(
        coalition[:,-1,:,1],
        np.broadcast_to(
            scores[1,sample],
            (2,len(sample))
        ),
        atol=2e-7,
        rtol=1e-6
    )

    print("PASS | Five-member candidate, frozen identity and coalition endpoint")

    print("\n=== U12-D | FEATURE AND MISSINGNESS INTERVENTIONS ===")
    print("Arm AUROC AP pAUC01")

    for name,s in zip(ARMS,scores):
        print(name,*np.round(metric(y,s),6))

    bootstrap(c,y,patient,scores,out)

    print("\n=== U12-D | SIGNED TERM VS DELETION ===")

    with (out/"deletion_summary.csv").open("w",newline="") as f:
        w = csv.writer(f)

        w.writerow([
            "group","name",
            "mean_abs_term",
            "mean_abs_deletion",
            "mean_signed_term",
            "mean_signed_deletion"
        ])

        for group,names,t,d in (
            ("lead",LEADS,lead_terms,lead_deleted),
            ("feature",FEATURES,feature_terms,feature_deleted)
        ):
            agreement = (
                np.argmax(abs(t),axis=1)
                == np.argmax(abs(d),axis=1)
            )

            print(
                group,
                "positive patient-weighted top agreement",
                float(summarize(
                    y,patient,agreement[:,None]
                )[0])
            )

            av = summarize(y,patient,abs(t))
            dv = summarize(y,patient,abs(d))

            signed = summarize(y,patient,t)
            signed_d = summarize(y,patient,d)

            print(
                "Relative signed discrepancy",
                float(
                    summarize(y,patient,abs(t-d)).sum()
                    / max(av.sum(),1e-12)
                )
            )

            for j in np.argsort(-av):
                values = [
                    av[j],
                    dv[j],
                    signed[j],
                    signed_d[j]
                ]

                print(names[j],*np.round(values,6))

                w.writerow([
                    group,names[j],*values
                ])

    shap = np.stack([
        exact(v) for v in coalition
    ])

    print("\n=== U12-E | EXACT EIGHT-GROUP SHAPLEY ===")

    for r,name in enumerate(REFS):
        sl = shap[r,:,:,0]
        sp = shap[r,:,:,1]

        agreement = (
            np.argmax(abs(sl),axis=1)
            == np.argmax(abs(reference_terms[r]),axis=1)
        )

        print(
            name,
            "top feature term vs logit Shapley",
            float(agreement.mean())
        )

        print("Positive-subset probability Shapley:")

        for j in np.argsort(-abs(sp[:32]).mean(0)):
            print(
                FEATURES[j],
                round(float(abs(sp[:32,j]).mean()),6),
                round(float(sp[:32,j].mean()),6)
            )

    print(
        "Top probability Shapley feature agreement across references",
        float(np.mean(
            np.argmax(abs(shap[0,:,:,1]),axis=1)
            == np.argmax(abs(shap[1,:,:,1]),axis=1)
        ))
    )

    require(
        before == {p:sha(p) for p in before},
        "Input modified"
    )

    np.savez_compressed(
        out/"audit.npz",
        ecg_id=ens["ecg_id"],
        patient_id=patient,
        target=y,
        arms=ARMS,
        scores=scores,
        leads=LEADS,
        features=FEATURES,
        lead_terms=lead_terms,
        lead_deletion=lead_deleted,
        feature_terms=feature_terms,
        feature_deletion=feature_deleted,
        reference_names=REFS,
        sample_ecg_id=ens["ecg_id"][sample],
        sample_target=y[sample],
        donor_ecg_id=ids[donors],
        reference_terms=reference_terms,
        coalitions=coalition,
        shapley=shap
    )

    (out/"manifest.json").write_text(
        json.dumps(dict(
            status="development_fidelity_audit",
            inputs=before,
            outputs={
                p.name:sha(p)
                for p in out.iterdir()
                if p.suffix in (".npz",".csv")
            },
            seed=20270109,
            reference_names=REFS,
            shapley_groups=(
                "8 feature groups over 12 leads; "
                "both channels jointly"
            ),
            endpoints=[
                "mean additive logit correction",
                "arithmetic mean of member probabilities"
            ],
            subset=(
                "32 AFIB positive and 32 negative, "
                "distinct patients"
            ),
            bootstrap=(
                "5000 patient-clustered draws; "
                "four simultaneous contrasts"
            )
        ),indent=2)+"\n"
    )

    print("PASS | Exact probability and logit Shapley additivity")
    print("PASS | Original weights, predictions and inputs unchanged; fold 8 only")
    print("DONE |",out)


if __name__ == "__main__":
    tests()

    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
