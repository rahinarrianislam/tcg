"""H8-B: nonlinear subtype attention with early-wave morphology."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.representation import h8a_residual_readout as h
from reproducibility.provenance import run

a,b,c,u = h.a,h.b,h.c,h.u

SOURCE = Path(
    'results/residual_readout'
)

ARMS = {
    "binary": (False,False,False),
    "split": (True,False,False),
    "split_morph": (True,True,False),
    "split_morph_rank": (True,True,True),
}

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

EPOCHS,BATCH = 8,256


class Readout(nn.Module):

    def __init__(self,prior):
        super().__init__()

        self.register_buffer(
            "prior",torch.as_tensor(prior,dtype=torch.float32)
        )

        self.embed = nn.Linear(48,32)
        self.p = nn.Linear(12,32)
        self.qrs = nn.Linear(42,32)

        self.identity = nn.Parameter(torch.randn(12,32)*.02)
        self.query = nn.Parameter(torch.randn(2,32)*.1)
        self.bias = nn.Parameter(torch.zeros(2,12))
        self.readout = nn.Parameter(torch.zeros(2,32))
        self.spatial = nn.Linear(384,2)

        nn.init.zeros_(self.spatial.weight)
        nn.init.zeros_(self.spatial.bias)

    def forward(self,x,m,base):

        p = torch.cat([m[...,:6],m[...,27:33]],-1)
        qrs = torch.cat([m[...,6:27],m[...,33:54]],-1)

        v = F.gelu(
            self.embed(x)
            + self.p(p)
            + self.qrs(qrs)
            + self.identity
        )

        att = (
            (v@self.query.T).transpose(1,2)/32**.5
            + self.bias
        ).softmax(-1)

        r = (
            ((att@v)*self.readout).sum(-1)
            + self.spatial(v.flatten(1))
        )

        z = base[:,None]+self.prior+r

        return torch.logsumexp(z,dim=1),z,att


def loss_fn(l,z,t,base,weight,cut,split,rank):

    loss = F.binary_cross_entropy_with_logits(
        l,(t>0).float()
    )

    if split:
        ix = (t-1).clamp_min(0)
        loss += .15*(
            weight[t]
            *(l-z.gather(1,ix[:,None]).squeeze(1))
        ).mean()

    if rank:

        neg = l[t==0]

        if len(neg):
            hard = neg.topk(
                max(1,(len(neg)+49)//50)
            ).values

            for k in (1,2):
                pos = l[t==k]

                if len(pos):
                    loss += .08*F.softplus(
                        hard[:,None]-pos[None,:]
                    ).mean()

        protect = (t==1)&(base>=cut)

        if protect.any():
            loss += .10*F.relu(
                base[protect]-l[protect]
            ).square().mean()

    return loss


def smoke():

    torch.manual_seed(42)
    net = Readout(np.log([.8,.2])).to(DEVICE)

    x = torch.randn(24,12,48,device=DEVICE)
    m = torch.randn(24,12,54,device=DEVICE)
    base = torch.linspace(-3,3,24,device=DEVICE)
    t = torch.arange(24,device=DEVICE)%3
    w = torch.tensor([0.,1.,1.],device=DEVICE)

    l,z,att = net(x,m,base)

    torch.testing.assert_close(
        l,base,atol=1e-6,rtol=1e-6
    )

    torch.testing.assert_close(
        att.sum(-1),torch.ones_like(att.sum(-1))
    )

    optim = torch.optim.AdamW(net.parameters(),lr=.001)

    for _ in range(2):

        optim.zero_grad()

        l,z,att = net(x,m,base)

        loss_fn(
            l,z,t,base,w,-10,True,True
        ).backward()

        assert all(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            for p in net.parameters()
        )

        optim.step()

    assert net.query.grad.abs().sum()>0

    print(
        "PASS | Zero residual, normalized attention and gradient flow"
    )


def summary(data,off,rows):

    out = np.empty((len(rows),12,54),np.float32)

    for j,i in enumerate(rows):

        v = data[off[i]:off[i+1]]

        z = np.concatenate([
            v[...,:24],v[...,34:37]
        ],-1)

        med = np.median(z,axis=0)

        out[j] = np.concatenate([
            med,np.median(abs(z-med),axis=0)
        ],-1)

    assert np.isfinite(out).all()

    return out


def scale(x):
    return (
        x.mean(0,dtype=np.float64).astype(np.float32),
        np.maximum(
            x.std(0,dtype=np.float64),.05
        ).astype(np.float32)
    )


def norm(x,mean,sd):
    return np.clip((x-mean)/sd,-8,8).astype(np.float32)


def ten(x,dtype=torch.float32):
    return torch.as_tensor(
        np.ascontiguousarray(x),
        device=DEVICE,dtype=dtype
    )


def predict(net,x,m,base):

    net.eval()
    probs,ats = [],[]

    with torch.no_grad():

        for j in range(0,len(x),512):

            l,_,att = net(
                x[j:j+512],
                m[j:j+512],
                base[j:j+512]
            )

            probs.append(l.sigmoid().cpu().numpy())
            ats.append(att.cpu().numpy())

    return (
        np.concatenate(probs).astype(float),
        np.concatenate(ats)
    )


def train_head(seed,arm,prior,X,M,P,Y,weight,cut):

    split,morph,rank = ARMS[arm]

    torch.manual_seed(seed)
    net = Readout(prior).to(DEVICE)

    optim = torch.optim.AdamW(
        net.parameters(),lr=.001,weight_decay=.01
    )

    rng = np.random.default_rng(seed)

    if not morph:
        M = torch.zeros_like(M)

    for epoch in range(EPOCHS):

        net.train()
        total = 0.

        batches = np.array_split(
            rng.permutation(len(Y)),
            (len(Y)+BATCH-1)//BATCH
        )

        for ix in batches:

            j = ten(ix,torch.long)

            optim.zero_grad()

            l,z,_ = net(X[j],M[j],P[j])

            loss = loss_fn(
                l,z,Y[j],P[j],
                weight,cut,split,rank
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                net.parameters(),5.
            )

            optim.step()

            total += float(loss.detach())*len(ix)

        assert np.isfinite(total)

        print(
            f"FIT | {seed} {arm} "
            f"epoch {epoch+1}/{EPOCHS} "
            f"loss={total/len(Y):.6f}"
        )

    return net


def transfer(out,selected,cuts,development_pid,prior,mm,ms):

    with np.load(c.SSL,allow_pickle=False) as r:

        ids,pid,y,e = (
            r[k] for k in (
                "ecg_id","patient_id","actual","eligible"
            )
        )

        frozen = r["seed_probabilities"]
        base = r["probabilities"][:,1].astype(float)

        np.testing.assert_array_equal(r["seeds"],a.SEEDS)
        np.testing.assert_array_equal(r["classes"],u.g.CLASSES)

    assert len(ids)==len(np.unique(ids))==2146
    assert not np.intersect1d(pid,development_pid).size

    t,fold = c.labels(ids,pid,y,e)
    keep = e[:,1]

    assert np.all(fold==9)

    np.testing.assert_array_equal(
        np.bincount(t[keep]),[1877,210,58]
    )

    with np.load(h.H7C/"predictions.npz",allow_pickle=False) as r:
        np.testing.assert_array_equal(r["ecg_id"],ids)
        np.testing.assert_array_equal(r["patient_id"],pid)
        np.testing.assert_array_equal(r["base"],base)

    with np.load(u.ua3.CACHE,allow_pickle=False) as r:
        lengths = dict(zip(r["ecg_id"],np.diff(r["offsets"])))

    off = np.r_[
        0,np.cumsum([lengths[j] for j in ids],dtype=np.int64)
    ]

    data = np.load(
        h.H7C/"original_40.npy",
        mmap_mode="r",allow_pickle=False
    )

    assert data.shape==(off[-1],12,40)

    M = ten(norm(
        summary(data,off,np.arange(len(ids))),mm,ms
    ))

    if not ARMS[selected][1]:
        M = torch.zeros_like(M)

    scores,atts = [],[]

    for i,seed in enumerate(a.SEEDS):

        encoder = u.u2.load_frozen(seed).eval()

        fit = a.extract(
            encoder,data,off,np.arange(len(ids))
        )

        np.testing.assert_allclose(
            fit[:,:5],frozen[i],atol=2e-6,rtol=2e-6
        )

        del encoder

        with np.load(out/f"scale_{seed}.npz",allow_pickle=False) as r:

            X = ten(norm(
                fit[:,53:].reshape(-1,12,48),
                r["mean"],r["scale"]
            ))

        net = Readout(prior).to(DEVICE)

        net.load_state_dict(torch.load(
            out/f"{selected}_{seed}.pt",
            map_location="cpu",weights_only=True
        ))

        p,att = predict(
            net,X,M,ten(h.logit(fit[:,1]))
        )

        scores.append(p)
        atts.append(att)

        print("PASS | Fold 9 frozen reproduction",seed)

        del net,X,fit

    p = np.mean(scores,axis=0)

    old = base>=cuts["frozen_98"]
    new = p>=cuts[f"{selected}_98"]

    np.testing.assert_array_equal(
        np.bincount(t[keep&old],minlength=3),[39,125,1]
    )

    dest = out/"transfer"
    dest.mkdir()

    np.savez_compressed(
        dest/"predictions.npz",
        ecg_id=ids,patient_id=pid,eligible=keep,
        target=t,base=base,probabilities=p,
        seed_probabilities=scores,
        attention=atts,old=old,new=new
    )

    print("=== H8-B | LOCKED FOLD 9 TRANSFER ===",selected)
    c.stats(pid[keep],t[keep],old[keep],new[keep],dest)


def worker(out):

    smoke()
    out.mkdir(parents=True,exist_ok=False)

    ids,pid,y,e,off,tr,va,_ = u.ua3.cohort()
    t,fold = c.labels(ids,pid,y,e)

    train = tr[e[tr,1]]
    dev = va[e[va,1]]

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

    with np.load(SOURCE/"fold8.npz",allow_pickle=False) as r:

        for k,v in [
            ("ecg_id",ids[dev]),
            ("patient_id",pid[dev]),
            ("target",tv),
            ("seeds",a.SEEDS),
        ]:
            np.testing.assert_array_equal(r[k],v)

        frozen = r["frozen"]

    data = np.load(
        u.SOURCE,mmap_mode="r",allow_pickle=False
    )

    mt = summary(data,off,train)
    mv = summary(data,off,dev)

    mm,ms = scale(mt)

    M = ten(norm(mt,mm,ms))
    V = ten(norm(mv,mm,ms))

    del mt,mv,data

    np.savez(
        out/"morph_scale.npz",mean=mm,scale=ms
    )

    prior = np.log(
        np.bincount(tt)[1:]/(tt>0).sum()
    )

    weight = ten(
        np.r_[0,len(tt)/(2*np.bincount(tt)[1:])]
    )

    Y = ten(tt,torch.long)

    scores = {name:[] for name in ARMS}
    atts = {name:[] for name in ARMS}

    print(
        "=== H8-B |",DEVICE,
        "| Cached embeddings and early-wave summaries ==="
    )

    for i,seed in enumerate(a.SEEDS):

        with np.load(
            SOURCE/f"embeddings_{seed}.npz",allow_pickle=False
        ) as r:

            np.testing.assert_array_equal(
                r["train_id"],ids[train]
            )

            np.testing.assert_array_equal(
                r["dev_id"],ids[dev]
            )

            fit,val = r["fit"],r["dev"]

        np.testing.assert_allclose(
            val[:,1],frozen[i],atol=2e-6,rtol=2e-6
        )

        ft = fit[:,53:].reshape(-1,12,48)
        fv = val[:,53:].reshape(-1,12,48)

        mean,sd = scale(ft)

        X = ten(norm(ft,mean,sd))
        W = ten(norm(fv,mean,sd))

        p,q = h.logit(fit[:,1]),h.logit(val[:,1])
        P,Q = ten(p),ten(q)

        cut = float(np.quantile(p[tt==0],.98))

        np.savez(
            out/f"scale_{seed}.npz",mean=mean,scale=sd
        )

        for arm in ARMS:

            net = train_head(
                seed,arm,prior,X,M,P,Y,weight,cut
            )

            pr,att = predict(
                net,W,
                V if ARMS[arm][1] else torch.zeros_like(V),
                Q
            )

            assert np.isfinite(pr).all()

            scores[arm].append(pr)
            atts[arm].append(att)

            torch.save(
                {
                    k:v.detach().cpu()
                    for k,v in net.state_dict().items()
                },
                out/f"{arm}_{seed}.pt"
            )

            del net

        del X,W,P,Q,fit,val,ft,fv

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

    np.savez_compressed(
        out/"attention.npz",
        **{k:np.stack(v) for k,v in atts.items()}
    )

    report = a.report(tv,pooled)
    report.to_csv(out/"ranking.csv",index=False)

    print(report.round(5).to_string(index=False))

    rows,cuts = [],{}

    for spec,cap in [(95,93),(98,37)]:

        for name,p in pooled.items():

            cut = b.threshold(p[tv==0],cap)

            fp,lvh,other = np.bincount(
                tv[p>=cut],minlength=3
            )

            assert fp<=cap

            rows.append([
                spec,name,cut,fp,lvh+other,lvh,other
            ])

            cuts[f"{name}_{spec}"] = cut

    table = pd.DataFrame(
        rows,
        columns="target_spec arm threshold FP TP LVH_TP other_TP".split()
    )

    print("=== H8-B | FOLD 8 SHARED FP BUDGET ===")
    print(table.round(6).to_string(index=False))

    tbl = table[table.target_spec==98].set_index("arm")
    base = tbl.loc["frozen"]

    assert (base.FP,base.LVH_TP,base.other_TP)==(37,136,2)

    eligible = tbl[
        (tbl.LVH_TP>=base.LVH_TP)
        &(tbl.other_TP>=base.other_TP+5)
    ]

    selected = (
        "none" if eligible.empty
        else eligible.sort_values(
            ["TP","other_TP"],
            ascending=False,kind="stable"
        ).index[0]
    )

    table.to_csv(out/"operating_points.csv",index=False)

    np.savez(
        out/"locked.npz",selected=selected,**cuts
    )

    print("ADVANCE TO LOCKED INTERNAL TRANSFER:",selected)

    if selected!="none":
        transfer(out,selected,cuts,pid,prior,mm,ms)

    print("PASS | No fold 10 or external scoring")
    print("DONE |",out)


if __name__=="__main__":

    torch.set_num_threads(2)

    if len(sys.argv)==2 and sys.argv[1]=="--check":

        smoke()

    elif len(sys.argv)==2:

        worker(Path(sys.argv[1]))

    else:

        out = Path("results/residual_attention")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Results already exist: {out}")

        inputs = [
            a.A,u.COHORT,u.SOURCE,
            SOURCE/"fold8.npz",
            c.SSL,u.ua3.CACHE,
            h.H7C/"predictions.npz",
            h.H7C/"original_40.npy",
            Path("experiments/representation/protocols/H8B.md"),
            *[
                SOURCE/f"embeddings_{s}.npz"
                for s in a.SEEDS
            ],
            *[
                u.u2.SOURCE/f"C_ssl_seed{s}.pt"
                for s in a.SEEDS
            ],
        ]

        rec = run(
            Path.cwd(),
            [sys.executable,"-B","-u","-m",__spec__.name,str(out)],
            inputs,[out],"results/_provenance",
            seeds=[*a.SEEDS,c.SEED]
        )

        if rec["status"]!="completed":
            raise SystemExit(1)
