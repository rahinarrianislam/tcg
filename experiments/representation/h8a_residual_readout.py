"""H8-A: frozen-lead residual readouts with subtype and operating-point losses."""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, check_grad
from scipy.special import expit, logsumexp

from experiments.representation import h7c_transfer as c
from reproducibility.provenance import run

a,b,u = c.a,c.b,c.u

ARMS = {
    "binary": (False,False),
    "split": (True,False),
    "binary_op": (False,True),
    "split_op": (True,True),
}

REG, SUB, OP = .01, .15, .10
H7C = Path('results/hypertrophy_transfer')

from experiments.representation.h8a_solver import basis as covariance_basis, fit as optimize_head
REUSE = Path('results/residual_readout_embeddings/embeddings_42.npz')


def logit(p):
    p = np.clip(np.asarray(p,dtype=np.float64),1e-7,1-1e-7)
    return np.log(p)-np.log1p(-p)


def score(w,x,base,prior):
    z = base[:,None] + prior + x @ w.reshape(x.shape[1],2)
    return logsumexp(z,axis=1), z


def objective(w,x,base,prior,t,cut,split,op):
    l,z = score(w,x,base,prior)
    q = np.exp(z-l[:,None])
    y = t>0
    neg = t==0
    protect = (t==1)&(base>=cut)

    loss = np.mean(np.logaddexp(0,l)-y*l) + REG/2*np.dot(w,w)
    dl = (expit(l)-y)/len(y)

    # Penalize errors around the training operating point.
    if op:
        for mask,sign,weight in [
            (neg,1,OP/.02),
            (protect,-1,OP),
            (t==2,-1,OP/4),
        ]:
            assert mask.any()
            h = np.maximum(sign*(l[mask]-cut),0)
            loss += weight*np.mean(h*h)/2
            dl[mask] += weight*sign*h/mask.sum()

    dz = dl[:,None]*q

    # Give both positive subtypes equal conditional-loss weight.
    if split:
        for k in (1,2):
            m = t==k
            loss += SUB/2*np.mean(l[m]-z[m,k-1])
            dz[m] += SUB/(2*m.sum())*q[m]
            dz[m,k-1] -= SUB/(2*m.sum())

    grad = (x.T @ dz).ravel()+REG*w
    return float(loss),grad


def smoke():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(48,7))
    x[:,-1]=1
    t = np.tile([0,0,1,2],12)
    base = rng.normal(size=len(t))
    prior = np.log([.8,.2])
    w = rng.normal(scale=.1,size=14)

    for split,op in ARMS.values():
        args = (x,base,prior,t,0.,split,op)
        err = check_grad(
            lambda v:objective(v,*args)[0],
            lambda v:objective(v,*args)[1],w
        )
        assert err<2e-6,err

    np.testing.assert_allclose(
        score(np.zeros(14),x,base,prior)[0],
        base,atol=1e-12
    )
    print("PASS | Four analytic gradients and zero-residual identity")


def design(v,mean,scale):
    x = np.array(v,dtype=np.float64,copy=True)
    x -= mean
    x /= scale
    return np.ascontiguousarray(
        np.column_stack([x,np.ones(len(x))])
    )


def transfer(out,selected,thresholds,dev_pid):
    # Selection and thresholds are fixed before scoring fold 9.
    with np.load(c.SSL,allow_pickle=False) as ref:
        ids,pid,y,e = (
            ref[k] for k in ("ecg_id","patient_id","actual","eligible")
        )
        frozen = ref["seed_probabilities"]
        base = ref["probabilities"][:,1].astype(float)
        np.testing.assert_array_equal(ref["seeds"],a.SEEDS)
        np.testing.assert_array_equal(ref["classes"],u.g.CLASSES)

    assert len(ids)==len(np.unique(ids))==2146
    assert not np.intersect1d(pid,dev_pid).size

    t,fold = c.labels(ids,pid,y,e)
    assert np.all(fold==9)
    keep = e[:,1]

    np.testing.assert_array_equal(
        np.bincount(t[keep]),[1877,210,58]
    )

    with np.load(H7C/"predictions.npz",allow_pickle=False) as r:
        np.testing.assert_array_equal(r["ecg_id"],ids)
        np.testing.assert_array_equal(r["patient_id"],pid)
        np.testing.assert_array_equal(r["base"],base)

    with np.load(u.ua3.CACHE,allow_pickle=False) as r:
        lengths = dict(zip(r["ecg_id"],np.diff(r["offsets"])))

    offsets = np.r_[
        0,np.cumsum([lengths[j] for j in ids],dtype=np.int64)
    ]

    data = np.load(
        H7C/"original_40.npy",mmap_mode="r",allow_pickle=False
    )
    assert data.shape==(offsets[-1],12,40)

    preds = []

    for i,seed in enumerate(a.SEEDS):
        model = u.u2.load_frozen(seed).eval()
        d = a.extract(model,data,offsets,np.arange(len(ids)))

        np.testing.assert_allclose(
            d[:,:5],frozen[i],atol=2e-6,rtol=2e-6
        )

        with np.load(out/f"head_{seed}.npz",allow_pickle=False) as h:
            x = design(d[:,53:],h["mean"],h["scale"])
            preds.append(expit(
                score(h[selected],x,logit(d[:,1]),h["prior"])[0]
            ))

        del model
        print("PASS | Fold 9 frozen reproduction",seed)

    p = np.mean(preds,axis=0)
    old = base>=thresholds["frozen_98"]
    new = p>=thresholds[f"{selected}_98"]

    np.testing.assert_array_equal(
        np.bincount(t[keep&old],minlength=3),[39,125,1]
    )

    dest = out/"transfer"
    dest.mkdir()

    np.savez_compressed(
        dest/"predictions.npz",
        ecg_id=ids,patient_id=pid,eligible=keep,
        target=t,base=base,probabilities=p,
        seed_probabilities=preds,old=old,new=new
    )

    print("=== H8-A | LOCKED FOLD 9 TRANSFER ===",selected)
    c.stats(pid[keep],t[keep],old[keep],new[keep],dest)


def worker(out):
    smoke()
    out.mkdir(parents=True,exist_ok=False)

    ids,pid,y,e,off,tr,va,_ = u.ua3.cohort()
    t,fold = c.labels(ids,pid,y,e)

    train = tr[e[tr,1]]
    keep = e[va,1]
    dev = va[keep]

    assert np.all(fold[train]<=7)
    assert np.all(fold[dev]==8)
    assert not np.intersect1d(pid[train],pid[dev]).size

    tt,tv = t[train],t[dev]

    np.testing.assert_array_equal(
        np.bincount(tt),[13091,1495,356]
    )
    np.testing.assert_array_equal(
        np.bincount(tv),[1861,213,55]
    )

    with np.load(b.SOURCE,allow_pickle=False) as ref:
        for k,v in [
            ("ecg_id",ids[dev]),
            ("patient_id",pid[dev]),
            ("target",tv),
            ("seeds",a.SEEDS),
        ]:
            np.testing.assert_array_equal(ref[k],v)

        frozen = ref["frozen"].copy()

    prior = np.log(np.bincount(tt)[1:]/(tt>0).sum())

    data = np.load(
        u.SOURCE,mmap_mode="r",allow_pickle=False
    )

    scores = {name:[] for name in ARMS}

    print("=== H8-A | SUBTYPE-AWARE RESIDUAL READOUT ===")
    print("Training recordings:",len(train))
    print("Development recordings:",len(dev))

    for i,seed in enumerate(a.SEEDS):
        if seed==42:
            with np.load(REUSE,allow_pickle=False) as cached:
                np.testing.assert_array_equal(cached["train_id"],ids[train])
                np.testing.assert_array_equal(cached["dev_id"],ids[dev])
                fit,val=cached["fit"],cached["dev"]
            assert fit.shape==(len(train),629)
            assert val.shape==(len(dev),629)
            assert np.isfinite(fit).all() and np.isfinite(val).all()
            print("REUSED | Verified seed 42 embeddings")
        else:
            model=u.u2.load_frozen(seed).eval()
            fit=a.extract(model,data,off,train)
            val=a.extract(model,data,off,va)[keep]
            del model
        np.testing.assert_allclose(val[:,1],frozen[i],atol=2e-6,rtol=2e-6)

        print("PASS | Frozen reproduction",seed)

        # Cache frozen embeddings for subsequent experiments.
        np.savez(
            out/f"embeddings_{seed}.npz",
            train_id=ids[train],dev_id=ids[dev],
            fit=fit,dev=val
        )

        sc = a.StandardScaler().fit(fit[:,53:])
        x = design(fit[:,53:],sc.mean_,sc.scale_)
        v = design(val[:,53:],sc.mean_,sc.scale_)

        p,q = logit(fit[:,1]),logit(val[:,1])
        cut = float(np.quantile(p[tt==0],.98))

        weights = {}

        B = covariance_basis(x,REG)
        for name,(split,op) in ARMS.items():
            result = optimize_head(objective,x,(x,p,prior,tt,cut,split,op),B,f"{seed} {name}")

            assert result.success,result.message
            weights[name] = result.x

            pred = expit(score(result.x,v,q,prior)[0])
            assert np.isfinite(pred).all()
            scores[name].append(pred)

            print(
                "FIT |",seed,name,
                "iterations",result.nit,
                "loss",round(result.fun,6)
            )

        np.savez(
            out/f"head_{seed}.npz",
            mean=sc.mean_,scale=sc.scale_,
            prior=prior,cut_train=cut,
            **weights
        )

        del fit,val,x,v

    stacks = {
        "frozen":frozen,
        **{k:np.stack(v) for k,v in scores.items()}
    }
    pooled = {k:v.mean(0) for k,v in stacks.items()}

    np.savez_compressed(
        out/"fold8.npz",
        ecg_id=ids[dev],patient_id=pid[dev],
        target=tv,seeds=a.SEEDS,**stacks
    )

    rank = a.report(tv,pooled)
    rank.to_csv(out/"ranking.csv",index=False)

    print("=== H8-A | FOLD 8 RANKING ===")
    print(rank.round(5).to_string(index=False))

    rows = []
    thresholds = {}

    for spec,cap in [(95,93),(98,37)]:
        for name,p in pooled.items():
            cut = b.threshold(p[tv==0],cap)
            call = p>=cut

            fp,lvh,other = np.bincount(
                tv[call],minlength=3
            )
            assert fp<=cap

            rows.append([
                spec,name,cut,fp,lvh+other,lvh,other
            ])
            thresholds[f"{name}_{spec}"] = cut

    table = pd.DataFrame(
        rows,
        columns="target_spec arm threshold FP TP LVH_TP other_TP".split()
    )

    print("=== H8-A | FOLD 8 SHARED FP BUDGET ===")
    print(table.round(6).to_string(index=False))

    tbl = table[table.target_spec==98].set_index("arm")
    base = tbl.loc["frozen"]

    assert (base.FP,base.LVH_TP,base.other_TP)==(37,136,2)

    eligible = tbl[
        (tbl.LVH_TP>=base.LVH_TP)
        &(tbl.other_TP>=base.other_TP+5)
    ]

    selected = "none"

    if len(eligible):
        selected = eligible.sort_values(
            ["TP","other_TP"],
            ascending=False,kind="stable"
        ).index[0]

    print("ADVANCE TO LOCKED INTERNAL TRANSFER:",selected)

    table.to_csv(out/"operating_points.csv",index=False)

    np.savez(
        out/"locked.npz",
        selected=selected,**thresholds
    )

    if selected!="none":
        transfer(out,selected,thresholds,pid)

    print("PASS | Frozen encoders and training-only fitting")
    print("PASS | No fold 10 or external evaluation")
    print("DONE |",out)


if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1]=="--check":
        smoke()

    elif len(sys.argv)==2:
        worker(Path(sys.argv[1]))

    else:
        out = Path("results/residual_readout")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Results already exist: {out}")

        inputs = [
            a.A,b.SOURCE,u.COHORT,u.SOURCE,
            Path("experiments/representation/protocols/H8A.md"),
            c.SSL,u.ua3.CACHE,
            H7C/"predictions.npz",
            H7C/"original_40.npy",
            *[
                u.u2.SOURCE/f"C_ssl_seed{s}.pt"
                for s in a.SEEDS
            ],
        ]

        inputs.append(REUSE)
        rec = run(
            Path.cwd(),
            [sys.executable,"-B","-u","-m",__spec__.name,str(out)],
            inputs,[out],"results/_provenance",
            seeds=[*a.SEEDS,c.SEED]
        )

        if rec["status"]!="completed":
            raise SystemExit(1)
