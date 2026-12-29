"""SSL2-A: matched mean-morphology versus individual-beat pretraining."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.representation import variable_lead_ssl as u2

ssl, ac, DEVICE = u2.ssl, u2.ac, u2.DEVICE

ROOT = Path("results/ssl2_beat_pretraining_v1")
EPOCHS = 6
LR = 1e-4


def make_mask(lengths, t, rng):
    """Mask heartbeat blocks, morphology groups, or complete lead groups."""

    mask = np.zeros((len(lengths), t, 12, 40), dtype=bool)

    for i, n in enumerate(lengths):
        n = int(n)
        mode = int(rng.integers(4))

        if mode < 2 and n > 1:
            count = min(n-1, max(1, int(np.ceil(.35*n))))
            start = int(rng.integers(n-count+1))
            mask[i,start:start+count,:,:] = True

        elif mode < 3:
            group = ssl.GROUPS[int(rng.integers(len(ssl.GROUPS)))]
            mask[i,:n,:,:][:,:,group] = True

        else:
            # Mask redundant limb leads together.
            if rng.integers(2) == 0:
                leads = np.arange(6)
            else:
                k = int(rng.integers(6,10))
                leads = np.arange(k,k+3)

            mask[i,:n,:,:][:,leads,:] = True

        assert mask[i,:n].any()
        assert not mask[i,n:].any()
        assert not mask[i,:n].all()

    return mask


def load_encoder(seed):
    model = ac.HierarchicalTransformer("H_physiological").to(DEVICE)

    state = torch.load(
        u2.SOURCE / f"pretrained_{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)
    return model


def temporal_tokens(enc, x, valid):
    """Extract original AC15 heartbeat tokens before temporal pooling."""

    b,t,l,_ = x.shape

    groups = torch.split(
        x[...,:33], [6,6,6,6,9], dim=-1
    )

    h = torch.stack([
        f(g) for f,g in zip(enc.wave_encoders,groups)
    ], dim=-2).reshape(-1,5,ac.WIDTH)

    h = enc.wave_attention(h + enc.wave_embedding)

    h = (
        h * torch.softmax(enc.wave_pool(h),dim=1)
    ).sum(dim=1)

    h = h.reshape(b,t,l,ac.WIDTH)

    h = h + enc.baseline_encoder(x[...,33:34])
    h = h + enc.physiology_encoder(x[...,34:40])

    h = h.permute(0,2,1,3).reshape(b*l,t,ac.WIDTH)

    visible = valid[:,None,:].expand(
        b,l,t
    ).reshape(b*l,t)

    h = enc.temporal_attention(
        h + enc.position[:,:t],
        src_key_padding_mask=~visible,
    )

    return h.reshape(
        b,l,t,ac.WIDTH
    ).permute(0,2,1,3)


class LocalSSL(nn.Module):

    def __init__(self, seed):
        super().__init__()

        ssl.seed_all(seed)

        self.encoder = load_encoder(seed)
        self.encoder.requires_grad_(False)

        # Keep the original post-pooling diagnostic blocks frozen.
        for m in (
            self.encoder.wave_encoders,
            self.encoder.wave_attention,
            self.encoder.wave_pool,
            self.encoder.baseline_encoder,
            self.encoder.physiology_encoder,
            self.encoder.temporal_attention,
        ):
            m.requires_grad_(True)

        for p in (
            self.encoder.wave_embedding,
            self.encoder.position,
            self.encoder.lead_embedding,
        ):
            p.requires_grad_(True)

        self.mask_value = nn.Parameter(torch.zeros(40))

        self.spatial = nn.MultiheadAttention(
            ac.WIDTH,
            ac.HEADS,
            dropout=ac.DROPOUT,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(ac.WIDTH)

        self.decoder = nn.Sequential(
            nn.Linear(ac.WIDTH,2*ac.WIDTH),
            nn.GELU(),
            nn.Linear(2*ac.WIDTH,40),
        )

    def forward(self,x,valid,mask):

        x = torch.where(mask,self.mask_value,x)

        h = temporal_tokens(self.encoder,x,valid)

        b,t,l,d = h.shape

        # Synchronized spatial context during pretraining.
        h = (
            h + self.encoder.lead_embedding[:,None]
        ).reshape(b*t,l,d)

        attended,_ = self.spatial(
            h,h,h,need_weights=False
        )

        h = self.norm(h+attended)

        return self.decoder(h).reshape(b,t,l,40)


def losses(p,x,mask):
    """Use matched weighting while varying target granularity."""

    n = mask.sum(dim=1)
    present = n > 0
    den = n.clamp_min(1)

    delta = torch.where(mask,p-x,0)

    mean = F.smooth_l1_loss(
        delta.sum(dim=1)/den,
        torch.zeros_like(den,dtype=p.dtype),
        reduction="none",
    )

    beat = F.smooth_l1_loss(
        delta,
        torch.zeros_like(delta),
        reduction="none",
    ).sum(dim=1)/den

    return torch.stack([
        (mean*present).sum(),
        (beat*present).sum(),
    ]), present.sum()


def smoke(model,features,offsets,idx):

    x,valid = ac.batch_data(
        features,offsets,idx[:8]
    )

    lengths = np.diff(offsets)[idx[:8]]

    mask = torch.from_numpy(
        make_mask(
            lengths,
            x.shape[1],
            np.random.default_rng(5),
        )
    ).to(DEVICE)

    model.eval()

    # Verify that manually extracted tokens match the original encoder.
    captured = []

    handle = model.encoder.temporal_attention.register_forward_hook(
        lambda m,a,z: captured.append(z)
    )

    with torch.no_grad():
        model.encoder(x,valid)

    handle.remove()

    with torch.no_grad():
        h = temporal_tokens(model.encoder,x,valid)

        expected = captured[0].reshape(
            x.shape[0],12,x.shape[1],ac.WIDTH
        ).permute(0,2,1,3)

        torch.testing.assert_close(
            h,expected,atol=1e-6,rtol=1e-6
        )

        p = model(x,valid,mask)

        changed = x.masked_fill(mask,1234)

        torch.testing.assert_close(
            p,
            model(changed,valid,mask),
            atol=1e-6,
            rtol=1e-6,
        )

        padded = x.masked_fill(
            ~valid[:,:,None,None],1234
        )

        torch.testing.assert_close(
            p[mask],
            model(padded,valid,mask)[mask],
            atol=1e-5,
            rtol=1e-5,
        )

    numerator,den = losses(
        model(x,valid,mask),x,mask
    )

    (numerator[1]/den).backward()

    grads = [
        p.grad for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]

    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads)>0

    model.zero_grad(set_to_none=True)

    print(
        "PASS | Pre-pooling equivalence, mask isolation, "
        "padding and gradients"
    )


def epoch(
    model,features,offsets,idx,arm,rng,optimizer=None
):

    training = optimizer is not None
    model.train(training)

    total = np.zeros(2)
    count = 0

    with torch.set_grad_enabled(training):

        for ii in ssl.batches(idx,training,rng):

            x,valid = ac.batch_data(
                features,offsets,ii
            )

            lengths = offsets[ii+1]-offsets[ii]

            mask = torch.from_numpy(
                make_mask(lengths,x.shape[1],rng)
            ).to(DEVICE)

            n,d = losses(
                model(x,valid,mask),x,mask
            )

            loss = n[arm]/d

            assert torch.isfinite(n).all() and d>0

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),1.0
                )

                optimizer.step()

            total += n.detach().cpu().numpy()
            count += d.item()

    return total/count


def pretrain(
    seed,name,arm,features,offsets,train,stop,out
):

    model = LocalSSL(seed).to(DEVICE)

    smoke(model,features,offsets,train)

    opt = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=LR,
    )

    resume = out/f"{name}_seed{seed}_resume.pt"
    history = []

    if resume.exists():
        z = torch.load(
            resume,map_location="cpu",weights_only=True
        )

        model.load_state_dict(z["state"])
        opt.load_state_dict(z["optimizer"])

        history = z["history"]

        print("RESUMED",name,seed,len(history))

    for ep in range(len(history)+1,EPOCHS+1):

        start = time.perf_counter()

        ssl.seed_all(seed+ep*100)

        tr = epoch(
            model,features,offsets,train,arm,
            np.random.default_rng(seed+ep*1000),
            opt,
        )

        va = epoch(
            model,features,offsets,stop,arm,
            np.random.default_rng(271828),
        )

        history.append({
            "epoch":ep,
            "train":tr.tolist(),
            "stop":va.tolist(),
        })

        ssl.save_model(resume,{
            "state":ssl.clone_state(model),
            "optimizer":opt.state_dict(),
            "history":history,
        })

        print(
            f"{name} seed={seed} epoch={ep}/{EPOCHS} "
            f"train_mean={tr[0]:.6f} "
            f"train_beat={tr[1]:.6f} "
            f"stop_mean={va[0]:.6f} "
            f"stop_beat={va[1]:.6f} "
            f"minutes={(time.perf_counter()-start)/60:.2f}",
            flush=True,
        )

    # Fixed final epoch gives both arms the same update budget.
    ssl.save_model(
        out/f"{name}_encoder_seed{seed}.pt",
        ssl.clone_state(model.encoder),
    )

    return model.encoder


@torch.no_grad()
def embeddings(model,features,offsets,idx):

    model.eval()
    captured = []

    handle = model.norm.register_forward_hook(
        lambda m,a,z: captured.append(z)
    )

    chunks = []

    try:
        for ii in ssl.batches(
            idx,False,np.random.default_rng(0)
        ):

            captured.clear()

            x,valid = ac.batch_data(
                features,offsets,ii
            )

            model(x,valid)

            assert len(captured)==1

            h = captured[0]

            assert h.shape == (len(ii),12,ac.WIDTH)

            chunks.append(h.flatten(1).cpu().numpy())

    finally:
        handle.remove()

    a = np.concatenate(chunks)

    assert np.isfinite(a).all()

    return a


def probe(model,features,offsets,train,test,y,e):

    x = embeddings(model,features,offsets,train)
    v = embeddings(model,features,offsets,test)

    scaler = StandardScaler()

    x = scaler.fit_transform(x)
    v = scaler.transform(v)

    p = np.empty((len(test),5))

    for j in range(5):

        mask = e[train,j]

        lr = LogisticRegression(
            C=1.0,solver="lbfgs",max_iter=2000
        )

        lr.fit(x[mask],y[train,j][mask])

        if lr.n_iter_[0] >= lr.max_iter:
            raise RuntimeError(
                f"Linear probe did not converge: {ssl.CLASSES[j]}"
            )

        p[:,j] = lr.predict_proba(v)[:,1]

    return p


def main():

    parser=argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("screen","confirm"),
        default="screen",
    )

    args=parser.parse_args()

    seeds = (
        u2.SEEDS[:1]
        if args.stage=="screen"
        else u2.SEEDS
    )

    ROOT.mkdir(parents=True,exist_ok=True)

    lock=(ROOT/".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX|fcntl.LOCK_NB,
    )

    digest=hashlib.sha256(Path(__file__).read_bytes())

    for m in (u2,ssl,ac):
        digest.update(Path(m.__file__).read_bytes())

    st=u2.CACHE.stat()

    digest.update(
        f"{st.st_size}:{st.st_mtime_ns}".encode()
    )

    for seed in u2.SEEDS:
        digest.update(
            (u2.SOURCE/f"pretrained_{seed}.pt").read_bytes()
        )

    from experiments.output_directory import output_directory
    out = output_directory('beat_pretraining', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True)

    cohort,folds = ssl.x.ml.load_cohort()

    y,e=ssl.x.ml.load_targets(cohort,folds)

    folds=np.asarray(folds)
    e=np.asarray(e,dtype=bool)
    y=np.where(e,y,0).astype(np.float32)

    ids=cohort.ecg_id.to_numpy()
    pid=cohort.patient_id.to_numpy()

    train=np.flatnonzero(folds<=7)
    stop=np.flatnonzero(folds==8)
    val=np.flatnonzero(folds==9)

    assert (
        len(train),len(stop),len(val)
    ) == (14953,2129,2146)

    for a,b in ((train,stop),(train,val),(stop,val)):
        assert not np.intersect1d(pid[a],pid[b]).size

    with np.load(u2.CACHE,allow_pickle=False) as z:

        np.testing.assert_array_equal(z["ecg_id"],ids)

        features=z["features"]
        offsets=z["offsets"].astype(np.int64)

    assert features.shape==(217001,12,40)
    assert features.dtype==np.float32
    assert np.isfinite(features).all()
    assert np.isin(folds,np.arange(1,10)).all()
    assert np.isin(y,[0,1]).all()
    assert len(offsets)==len(ids)+1
    assert offsets[0]==0
    assert offsets[-1]==217001
    assert np.all(np.diff(offsets)>0)

    if args.stage=="confirm":

        with np.load(
            u2.SOURCE/"C_ssl_ensemble.npz",
            allow_pickle=False,
        ) as z:

            for key,a in (
                ("ecg_id",ids[val]),
                ("patient_id",pid[val]),
                ("actual",y[val]),
                ("eligible",e[val]),
                ("classes",ssl.CLASSES),
            ):
                np.testing.assert_array_equal(z[key],a)

    test=stop if args.stage=="screen" else val

    names=(
        "original_pretrained",
        "matched_mean",
        "masked_beat",
    )

    outputs={k:[] for k in names}

    print("=== SSL2-A | MASKED INDIVIDUAL BEATS ===")
    print("Stage:",args.stage,"Device:",DEVICE,"Output:",out)
    print("PASS | Patient split and source morphology alignment")

    for seed in seeds:

        for name in names:

            save=out/f"{name}_{args.stage}_seed{seed}.npz"

            if save.exists():

                with np.load(save,allow_pickle=False) as z:
                    np.testing.assert_array_equal(
                        z["ecg_id"],ids[test]
                    )

                    p=z["probabilities"]

                print("REUSED",save)

            else:

                if name=="original_pretrained":
                    model=load_encoder(seed)

                else:
                    model=pretrain(
                        seed,name,int(name=="masked_beat"),
                        features,offsets,train,stop,out,
                    )

                p=probe(
                    model,features,offsets,train,test,y,e
                )

                u2.save_npz(
                    save,ecg_id=ids[test],probabilities=p
                )

                del model

                if DEVICE.type=="mps":
                    torch.mps.empty_cache()

            assert p.shape==(len(test),5)
            assert np.isfinite(p).all()

            outputs[name].append(p)

            print("PROBE",name,seed)

            print(
                ssl.metrics(y[test],e[test],p)
                .round(6).to_string(index=False)
            )

    tables=[]

    for name in names:

        sp=np.stack(outputs[name])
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

        tables.append(table)

    report=pd.concat(tables,ignore_index=True)

    report.to_csv(
        out/f"{args.stage}_metrics.csv",index=False
    )

    print(
        "=== LINEAR PROBE | FOLD",
        8 if args.stage=="screen" else 9,
        "===",
    )

    print(report.round(6).to_string(index=False))
    print("DONE |",out)


if __name__=="__main__":
    main()
