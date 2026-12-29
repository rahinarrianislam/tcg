"""UA2: matched pooled versus synchronized early cross-lead attention."""

import argparse
import fcntl
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.representation import variable_lead_ssl as u2

ssl, ac, DEVICE = u2.ssl, u2.ac, u2.DEVICE
ROOT = Path("results/ua2_spatial_ssl_v1")
EPOCHS, LR = 6, 1e-4


class SpatialResidual(nn.Module):

    def __init__(self):
        super().__init__()

        self.norm = nn.LayerNorm(ac.WIDTH)

        self.attn = nn.MultiheadAttention(
            ac.WIDTH,
            ac.HEADS,
            batch_first=True,
            dropout=0.0,
        )

        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, h, valid, lead_embedding, synchronized):

        b,t,l,d = h.shape

        h = h.masked_fill(
            ~valid[:,:,None,None], 0
        )

        if synchronized:

            z = self.norm(
                h + lead_embedding[:,None]
            )

            z = z.reshape(b*t,l,d)

            delta,_ = self.attn(
                z,z,z,need_weights=False
            )

            delta = delta.reshape(b,t,l,d)

        else:
            # Equal-capacity recording-level spatial control.
            pooled = h.sum(dim=1)/valid.sum(dim=1)[:,None,None]

            z = self.norm(pooled + lead_embedding)

            delta,_ = self.attn(
                z,z,z,need_weights=False
            )

            delta = delta[:,None].expand(b,t,l,d)

        return delta.masked_fill(
            ~valid[:,:,None,None],0
        )


class SpatialSSL(nn.Module):

    def __init__(self, seed, synchronized):
        super().__init__()

        ssl.seed_all(seed)

        self.base = u2.load_frozen(seed).eval()
        self.base.requires_grad_(False)

        self.adapter = SpatialResidual().to(DEVICE)
        self.synchronized = synchronized

    def forward(self,x,valid):

        b,t,l,_ = x.shape

        def inject(module,args):

            h = args[0].reshape(
                b,l,t,ac.WIDTH
            ).permute(0,2,1,3)

            delta = self.adapter(
                h,
                valid,
                self.base.lead_embedding,
                self.synchronized,
            )

            delta = delta.permute(
                0,2,1,3
            ).reshape(b*l,t,ac.WIDTH)

            return (args[0]+delta,*args[1:])

        handle = self.base.temporal_attention.register_forward_pre_hook(
            inject
        )

        try:
            return self.base(x,valid)
        finally:
            handle.remove()


def smoke(model,features,offsets,idx):

    x,valid = ac.batch_data(
        features,offsets,idx[:8]
    )

    model.eval()

    with torch.no_grad():

        expected,att = model.base(x,valid)
        actual,att2 = model(x,valid)

        torch.testing.assert_close(
            actual,expected,atol=1e-6,rtol=1e-6
        )

        torch.testing.assert_close(
            att2,att,atol=1e-6,rtol=1e-6
        )

    actual,_ = model(x,valid)

    actual.square().mean().backward()

    grads = [
        p.grad for p in model.adapter.parameters()
        if p.grad is not None
    ]

    assert grads
    assert all(torch.isfinite(g).all() for g in grads)

    assert (
        model.adapter.attn.out_proj.weight.grad
        .abs().sum().item()>0
    )

    assert all(
        p.grad is None for p in model.base.parameters()
    )

    model.zero_grad(set_to_none=True)

    # Verify synchronization and padding with a nonzero residual.
    with torch.no_grad():

        weight = model.adapter.attn.out_proj.weight

        weight.copy_(
            torch.eye(ac.WIDTH,device=DEVICE)*.05
        )

        a,_ = model(x,valid)

        b,_ = model(
            x.masked_fill(~valid[:,:,None,None],100),
            valid,
        )

        torch.testing.assert_close(
            a,b,atol=1e-5,rtol=1e-5
        )

        h = torch.randn(
            2,4,12,ac.WIDTH
        ).to(DEVICE)

        v = torch.ones(
            2,4,dtype=torch.bool,device=DEVICE
        )

        z = model.adapter(
            h,v,model.base.lead_embedding,True
        )

        changed = h.clone()
        changed[:,1,0,0] += 5

        q = model.adapter(
            changed,v,model.base.lead_embedding,True
        )

        torch.testing.assert_close(
            z[:,[0,2,3]],
            q[:,[0,2,3]],
            atol=1e-6,
            rtol=1e-6,
        )

        assert (
            z[:,1,1:]-q[:,1,1:]
        ).abs().max().item()>1e-7

        weight.zero_()

    print(
        "PASS | Frozen reproduction, gradients, "
        "padding and synchronized interaction"
    )


def epoch(
    model,features,offsets,idx,y,e,opt=None,seed=0
):

    model.eval()

    train = opt is not None
    num = den = 0.0
    pred = []

    with torch.set_grad_enabled(train):

        for ii in ssl.batches(
            idx,train,np.random.default_rng(seed)
        ):

            x,valid = ac.batch_data(
                features,offsets,ii
            )

            logits,_ = model(x,valid)

            target = torch.from_numpy(y[ii]).to(DEVICE)
            eligible = torch.from_numpy(e[ii]).to(DEVICE)

            n = (
                F.binary_cross_entropy_with_logits(
                    logits,target,reduction="none"
                )*eligible
            ).sum()

            d = eligible.sum()
            loss = n/d.clamp_min(1)

            assert torch.isfinite(loss)

            if train:

                opt.zero_grad(set_to_none=True)
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.adapter.parameters(),1.0
                )

                opt.step()

            else:
                pred.append(logits.sigmoid().cpu().numpy())

            num += n.item()
            den += d.item()

    return num/den,None if train else np.concatenate(pred)


def train_arm(
    model,name,seed,features,offsets,
    train,stop,y,e,baseline,out
):

    opt = torch.optim.AdamW(
        model.adapter.parameters(),lr=LR
    )

    path = out/f"{name}_seed{seed}_resume.pt"

    best = baseline
    best_state = ssl.clone_state(model.adapter)

    history = []

    if path.exists():

        z = torch.load(
            path,map_location="cpu",weights_only=True
        )

        model.adapter.load_state_dict(z["state"])
        opt.load_state_dict(z["optimizer"])

        best = z["best"]
        best_state = z["best_state"]
        history = z["history"]

        print("RESUMED",name,seed,len(history))

    for ep in range(len(history)+1,EPOCHS+1):

        start = time.perf_counter()

        tr,_ = epoch(
            model,features,offsets,train,y,e,
            opt,seed+ep*1000,
        )

        va,_ = epoch(
            model,features,offsets,stop,y,e
        )

        history.append({
            "epoch":ep,
            "train":tr,
            "stop":va,
        })

        if va < best:
            best = va
            best_state = ssl.clone_state(model.adapter)

        ssl.save_model(path,{
            "state":ssl.clone_state(model.adapter),
            "optimizer":opt.state_dict(),
            "best":best,
            "best_state":best_state,
            "history":history,
        })

        print(
            f"{name} seed={seed} epoch={ep}/{EPOCHS} "
            f"train={tr:.6f} stop={va:.6f} "
            f"minutes={(time.perf_counter()-start)/60:.2f}",
            flush=True,
        )

    model.adapter.load_state_dict(
        best_state,strict=True
    )

    ssl.save_model(
        out/f"{name}_seed{seed}.pt",{
            "state_dict":best_state,
            "seed":seed,
            "strategy":name,
            "best_stop":best,
            "history":history,
        }
    )

    return best


def main():

    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("screen","confirm"),
        default="screen",
    )

    args=parser.parse_args()

    seeds=u2.SEEDS[:1] if args.stage=="screen" else u2.SEEDS

    ROOT.mkdir(parents=True,exist_ok=True)

    lock=(ROOT/".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX|fcntl.LOCK_NB
    )

    digest=hashlib.sha256(
        Path(__file__).read_bytes()
    )

    for m in (u2,ac,ssl):
        digest.update(Path(m.__file__).read_bytes())

    stat=u2.CACHE.stat()

    digest.update(
        f"{stat.st_size}:{stat.st_mtime_ns}".encode()
    )

    for seed in u2.SEEDS:
        digest.update(
            (u2.SOURCE/f"C_ssl_seed{seed}.pt").read_bytes()
        )

    from experiments.output_directory import output_directory
    out = output_directory('spatial_self_supervision', digest.hexdigest()[:20])

    out.mkdir(exist_ok=True)

    cohort,folds=ssl.x.ml.load_cohort()

    y,e=ssl.x.ml.load_targets(cohort,folds)

    ids=cohort.ecg_id.to_numpy()
    pid=cohort.patient_id.to_numpy()

    folds=np.asarray(folds)
    e=np.asarray(e,dtype=bool)
    y=np.where(e,y,0).astype(np.float32)

    train=np.flatnonzero(folds<=7)
    stop=np.flatnonzero(folds==8)
    val=np.flatnonzero(folds==9)

    assert (
        len(train),len(stop),len(val)
    )==(14953,2129,2146)

    assert np.isin(folds,np.arange(1,10)).all()
    assert np.isin(y,[0,1]).all()

    for a,b in ((train,stop),(train,val),(stop,val)):
        assert not np.intersect1d(pid[a],pid[b]).size

    with np.load(u2.CACHE,allow_pickle=False) as z:

        np.testing.assert_array_equal(
            z["ecg_id"],ids
        )

        features=z["features"]
        offsets=z["offsets"].astype(np.int64)

    assert features.shape==(217001,12,40)
    assert features.dtype==np.float32
    assert np.isfinite(features).all()

    assert len(offsets)==len(ids)+1
    assert offsets[0]==0
    assert offsets[-1]==len(features)
    assert np.all(np.diff(offsets)>0)

    source=None

    if args.stage=="confirm":

        with np.load(
            u2.SOURCE/"C_ssl_ensemble.npz",
            allow_pickle=False,
        ) as z:

            for k,a in (
                ("ecg_id",ids[val]),
                ("patient_id",pid[val]),
                ("classes",ssl.CLASSES),
                ("seeds",u2.SEEDS),
                ("actual",y[val]),
                ("eligible",e[val]),
            ):
                np.testing.assert_array_equal(z[k],a)

            source=z["seed_probabilities"]

    test=stop if args.stage=="screen" else val

    names=(
        "frozen",
        "pooled_context",
        "synchronized",
    )

    results={name:[] for name in names}

    print("=== UA2 | SYNCHRONIZED EARLY CROSS-LEAD ATTENTION ===")
    print("Stage:",args.stage,"Device:",DEVICE,"Output:",out)
    print("PASS | Cohort, patient split and morphology alignment")

    for seed in seeds:

        model=SpatialSSL(seed,False)

        smoke(model,features,offsets,train)

        print(
            "Adapter parameters:",
            sum(p.numel() for p in model.adapter.parameters()),
        )

        baseline,p_stop=epoch(
            model.base,features,offsets,stop,y,e
        )

        p=p_stop if args.stage=="screen" else epoch(
            model.base,features,offsets,test,y,e
        )[1]

        if source is not None:

            np.testing.assert_allclose(
                p,
                source[u2.SEEDS.index(seed)],
                atol=1e-6,
                rtol=1e-6,
            )

        results["frozen"].append(p)

        print(
            f"Frozen seed={seed} stop={baseline:.6f}"
        )

        del model

        for name,sync in (
            ("pooled_context",False),
            ("synchronized",True),
        ):

            model=SpatialSSL(seed,sync)

            smoke(model,features,offsets,train)

            best=train_arm(
                model,name,seed,features,offsets,
                train,stop,y,e,baseline,out,
            )

            _,p=epoch(
                model,features,offsets,test,y,e
            )

            assert p.shape==(len(test),5)
            assert np.isfinite(p).all()

            results[name].append(p)

            print(
                f"SELECTED | {name} seed={seed} stop={best:.6f}"
            )

            del model

            if DEVICE.type=="mps":
                torch.mps.empty_cache()

    frames=[]

    for name in names:

        sp=np.stack(results[name])
        p=sp.mean(axis=0)

        u2.save_npz(
            out/f"{name}_{args.stage}_ensemble.npz",
            ecg_id=ids[test],
            patient_id=pid[test],
            actual=y[test],
            eligible=e[test],
            classes=np.array(ssl.CLASSES),
            seeds=np.array(seeds),
            probabilities=p,
            seed_probabilities=sp,
        )

        table=ssl.metrics(y[test],e[test],p)
        table.insert(0,"strategy",name)

        frames.append(table)

    report=pd.concat(frames,ignore_index=True)

    report.to_csv(
        out/f"{args.stage}_metrics.csv",index=False
    )

    print(
        "=== FOLD",
        8 if args.stage=="screen" else 9,
        "RESULTS ===",
    )

    print(report.round(6).to_string(index=False))
    print("DONE |",out)


if __name__=="__main__":
    main()
