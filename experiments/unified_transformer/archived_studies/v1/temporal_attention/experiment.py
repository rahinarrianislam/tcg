import ast
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score

CODES = ["AFIB", "STACH", "SBRAD", "PAC"]
FEATURES = [
    "beat_count", "rate_bpm", "RR_CV",
    "RR_RMSSD_s", "short_RR_fraction",
]
ARMS = [
    "frozen", "real_bce", "permuted_bce",
    "real_tail", "permuted_tail",
]
SEED = 43


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def eq(a, b):
    np.testing.assert_array_equal(a, b)


def cols(codes, wanted):
    return np.array([
        np.flatnonzero(
            np.asarray(codes).astype(str) == c
        ).item()
        for c in wanted
    ])


def physical(t):
    off = t["offsets"]
    names = t["feature_names"].astype(str)
    x = t["physical"]
    obs = t["observed"].astype(bool)

    require(
        off[0] == 0
        and len(off) == len(t["ecg_id"]) + 1
        and np.all(np.diff(off) > 0),
        "Offsets",
    )
    require(
        x.shape == obs.shape == (off[-1], len(names)),
        "Timing dimensions",
    )

    j, k = cols(names, ["previous_rr_s", "following_rr_s"])
    v = np.full((len(off)-1, 5), np.nan)

    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        p = x[a:b, j]
        m = obs[a:b, j]
        q = x[a:b, k]
        n = obs[a:b, k]

        require(not m[0] and not n[-1], "Boundary masks")
        eq(m[1:], n[:-1])

        np.testing.assert_allclose(
            p[1:][m[1:]], q[:-1][n[:-1]],
            atol=1e-7, rtol=1e-6,
        )

        r = p[m]
        require(
            np.isfinite(r).all() and np.all(r > 0),
            "RR validity",
        )

        v[i, 0] = b-a

        if len(r):
            med = np.median(r)
            v[i, 1] = 60/med
            v[i, 4] = np.mean(r < .8*med)

        if len(r) >= 2:
            v[i, 2] = np.std(r)/np.mean(r)
            pair = m[1:] & m[:-1]

            if pair.any():
                v[i, 3] = np.sqrt(np.mean(
                    (p[1:][pair]-p[:-1][pair])**2
                ))

    return v


def condition(v, train):
    center = np.nanmedian(v[train], axis=0)
    scale = (
        np.nanquantile(v[train], .75, axis=0)
        - np.nanquantile(v[train], .25, axis=0)
    )

    scale = np.where(
        scale > 1e-8,
        scale,
        np.nanstd(v[train], axis=0),
    )

    require(
        np.isfinite(center).all()
        and np.isfinite(scale).all()
        and np.all(scale > 0),
        "Scale",
    )

    valid = np.isfinite(v)
    z = np.arcsinh(
        (np.where(valid, v, center)-center)/scale
    )

    x = np.stack([z, ~valid], axis=-1).astype(np.float32)

    return x, center, scale


def donors(patient, train, dev):
    rng = np.random.default_rng(20270104)
    donor = np.full(len(patient), -1, dtype=int)

    for ix in (train, dev):
        unique = np.unique(patient[ix])
        rng.shuffle(unique)

        groups = [
            rng.permutation(ix[patient[ix] == p])
            for p in unique
        ]

        order = np.concatenate(groups)
        shift = max(map(len, groups))

        require(
            shift*2 <= len(order),
            "Cannot construct disjoint permutation",
        )

        donor[order] = np.roll(order, shift)

    require(
        np.all(donor >= 0)
        and len(np.unique(donor)) == len(patient),
        "Donor bijection",
    )

    require(
        np.all(patient != patient[donor]),
        "Donor patient overlap",
    )

    eq(np.sort(donor[train]), np.sort(train))
    eq(np.sort(donor[dev]), np.sort(dev))

    return donor


def matched(y, s, ge, fold):
    d = np.zeros_like(y, dtype=bool)

    for f in range(5):
        tr = fold != f

        for j in range(y.shape[1]):
            n = tr & ~y[:, j]
            budget = int(ge[n, j].sum())
            values = np.sort(s[n, j])[::-1]

            cut = (
                -np.inf
                if budget == len(values)
                else np.nextafter(values[budget], np.inf)
            )

            d[~tr, j] = s[~tr, j] >= cut

    return d


def rates(y, d):
    return np.stack([
        (y & d).sum(0)/y.sum(0),
        (~y & ~d).sum(0)/(~y).sum(0),
    ])


def plan(y, s):
    i = np.argsort(-s, kind="stable")
    v = s[i]

    return (
        i,
        np.r_[0, np.flatnonzero(v[1:] != v[:-1])+1],
        y[i],
    )


def partial(w, p, m=.01):
    i, starts, y = p
    w = w[:, i]

    pos = np.add.reduceat(w*y, starts, axis=1)
    neg = np.add.reduceat(w*(1-y), starts, axis=1)

    require(
        np.all(pos.sum(1) > 0)
        and np.all(neg.sum(1) > 0),
        "Empty bootstrap class",
    )

    dx = neg/neg.sum(1, keepdims=True)
    dy = pos/pos.sum(1, keepdims=True)

    x = dx.cumsum(1)-dx
    yy = dy.cumsum(1)-dy

    width = np.minimum(dx, np.maximum(m-x, 0))

    frac = np.divide(
        width, dx,
        out=np.zeros_like(dx),
        where=dx > 0,
    )

    area = (width*(yy+.5*dy*frac)).sum(1)

    return .5*(1+(area-.5*m*m)/(m-.5*m*m))


def stats(y, patient, pred, out):
    # AFIB and STACH are the locked primary endpoints.
    ref = [0, 4, 1]

    plans = [
        [plan(y[:, j], p[:, j]) for j in range(2)]
        for p in pred
    ]

    def evaluate(w):
        vals = np.stack([
            np.stack([partial(w, p) for p in pair], axis=1)
            for pair in plans
        ], axis=1)

        return vals[:, 3:4, :] - vals[:, ref, :]

    point = evaluate(np.ones((1, len(y))))[0]

    _, ix = np.unique(patient, return_inverse=True)
    n = ix.max()+1
    rng = np.random.default_rng(20270105)

    draws = []

    for b in range(40):
        w = np.stack([
            np.bincount(
                rng.integers(n, size=n),
                minlength=n,
            )
            for _ in range(50)
        ])[:, ix]

        draws.append(evaluate(w))

    draws = np.concatenate(draws)
    se = draws.std(0, ddof=1)

    standardized = np.divide(
        draws-point, se,
        out=np.zeros_like(draws),
        where=se > 0,
    )

    crit = np.quantile(
        np.max(abs(standardized), axis=(1, 2)),
        .95,
    )

    lo = point-crit*se
    hi = point+crit*se

    print("\n=== PRIMARY PAIRED pAUC | SINGLE MEMBER ===")

    for i, r in enumerate(ref):
        for j, c in enumerate(CODES[:2]):
            print(
                c, "real_tail minus", ARMS[r],
                *np.round([
                    point[i, j], lo[i, j], hi[i, j],
                ], 6),
            )

    np.savez_compressed(
        out/"bootstrap.npz",
        codes=CODES[:2],
        references=[ARMS[r] for r in ref],
        draws=draws,
        difference=point,
        lower=lo,
        upper=hi,
    )


def numerical_tests():
    rng = np.random.default_rng(44)

    for _ in range(100):
        y = np.r_[
            np.zeros(180, dtype=bool),
            np.ones(20, dtype=bool),
        ]

        s = rng.integers(0, 35, len(y))
        w = rng.integers(1, 5, len(y))

        for m in (.01, .02):
            np.testing.assert_allclose(
                partial(w[None], plan(y, s), m)[0],
                roc_auc_score(
                    y, s, sample_weight=w, max_fpr=m,
                ),
                atol=1e-12,
            )

    p = np.array([1, 1, 2, 3, 4, 4, 5, 6])
    donors(p, np.arange(4), np.arange(4, 8))

    print("PASS | Weighted partial ROC and donor tests")


def architecture(torch):
    nn = torch.nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()

            self.identity = nn.Parameter(
                torch.randn(5, 16)*.1
            )

            self.key = nn.Linear(2, 16, bias=False)

            self.query = nn.Parameter(
                torch.randn(4, 16)*.1
            )

            # Zero initialization preserves original logits.
            self.coeff = nn.Parameter(
                torch.zeros(4, 5, 3)
            )

        def forward(self, x):
            z, missing = x.unbind(-1)

            key = torch.tanh(
                self.key(x)+self.identity
            )

            weights = torch.softmax(
                torch.einsum(
                    "bfi,ci->bcf", key, self.query,
                )/4.,
                dim=-1,
            )

            basis = torch.stack([
                z.clamp_min(0),
                (-z).clamp_min(0),
                missing,
            ], dim=-1)

            value = torch.einsum(
                "bfk,cfk->bcf", basis, self.coeff,
            )

            terms = weights*value

            return terms.sum(-1), terms

    return Head


def loss_fn(z, y, weight, tail, torch):
    F = torch.nn.functional

    loss = F.binary_cross_entropy_with_logits(
        z, y, pos_weight=weight,
    )

    if tail:
        terms = []

        for k in range(y.shape[1]):
            p = z[y[:, k] == 1, k]
            n = z[y[:, k] == 0, k]

            if len(p) and len(n):
                # Emphasize the hardest 2% of training negatives.
                n = n.topk(
                    max(1, math.ceil(.02*len(n)))
                ).values

                terms.append(
                    F.softplus(
                        1+n[:, None]-p[None, :]
                    ).mean()
                )

        if terms:
            loss = loss+.25*torch.stack(terms).mean()

    return loss


def torch_tests(torch, Head):
    x = torch.randn(12, 5, 2)
    x[..., 1] = 0

    y = (
        torch.arange(12)[:, None] % 3 == 0
    ).float().expand(12, 4)

    h = Head()
    z, t = h(x)

    require(
        torch.equal(z, torch.zeros_like(z)),
        "Initial identity",
    )

    torch.testing.assert_close(z, t.sum(-1))

    l = loss_fn(z, y, torch.ones(4), True, torch)
    l.backward()

    require(
        all(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            for p in h.parameters()
        ),
        "Gradient",
    )

    opt = torch.optim.AdamW(h.parameters(), lr=.003)
    opt.step()

    z, t = h(x)

    torch.testing.assert_close(z, t.sum(-1))

    require(
        torch.isfinite(z).all() and z.abs().max() > 0,
        "Nonzero learned evidence",
    )

    print("PASS | Initial identity, finite gradients, additive evidence")


def main(out):
    import torch
    from torch import nn
    from torch.nn import functional as F

    from experiments.representation import u10a2_unified as a
    from experiments.representation import u10b23_replication as r

    torch.set_num_threads(2)

    Head = architecture(torch)
    torch_tests(torch, Head)

    root = Path.cwd()
    runs = Path.home()/"tcg-runs"

    hp = runs/"r2c3h5.bHWvfx"
    bp = runs/"u11b1-retry.6uorOK"

    tp = root/(
        "results/u9b_timing_v1/"
        "20261229_011822_773824/timing_features.npz"
    )

    qp = runs/"r2c3e2-f.T9LFC1/normalized.npz"
    source = runs/"r2c3h.f1OjRX/analysis.py"

    manifest = json.loads(
        (hp/"candidate_manifest.json").read_text()
    )

    bp_manifest = json.loads(
        (bp/"manifest.json").read_text()
    )

    member = next(
        m for m in manifest["members"]
        if (m["encoder"], m["fusion"]) == (43, 43)
    )

    basep = Path(member["base"])
    headp = Path(member["observable"])

    ep = root/(
        "results/u10b4b_encoders_v1/"
        "20261229_022500_256640/morphology_seed43.npz"
    )

    inputs = [
        hp/"candidate_scores.npz",
        hp/"candidate_manifest.json",
        bp/"paired_predictions.npz",
        bp/"manifest.json",
        tp, qp, source, basep, headp, ep,
    ]

    before = {str(p): digest(p) for p in inputs}

    require(
        before[str(inputs[0])] == manifest["prediction_sha256"],
        "H5 hash",
    )

    require(
        before[str(inputs[2])] == bp_manifest["output_sha256"],
        "B1 hash",
    )

    require(
        before[str(basep)] == member["base_sha256"]
        and before[str(headp)] == member["observable_sha256"],
        "Checkpoint hashes",
    )

    require(
        before[str(tp)] ==
        "28a71ebe99db613d656093e357070296757acf084549f1d8ec4b0c3dafcfa5e1",
        "Timing hash",
    )

    h, b, t, q = map(load, [inputs[0], inputs[2], tp, qp])

    d = a.load_data(True)
    train, dev = d["train"], d["dev"]

    require(
        len(train) == 15239 and len(dev) == 2173,
        "Fold size",
    )

    require(
        set(d["fold"][train]) == set(range(1, 8))
        and np.all(d["fold"][dev] == 8),
        "Fold isolation",
    )

    require(
        set(d["patient"][train]).isdisjoint(d["patient"][dev]),
        "Patient isolation",
    )

    require(np.all(d["mask"] == 1), "Unexpected masks")

    for z in (t, q):
        for k, dk in (
            ("ecg_id", "ids"),
            ("patient_id", "patient"),
            ("fold", "fold"),
            ("offsets", "offsets"),
        ):
            eq(z[k], d[dk])

    for z in (h, b):
        eq(z["ecg_id"], d["ids"][dev])
        eq(z["patient_id"], d["patient"][dev])

    eq(h["codes"].astype(str), d["codes"].astype(str))
    eq(h["target"], d["y"][dev])
    eq(h["arms"], ["original", "real", "permuted"])

    jc = cols(h["codes"], CODES)
    bc = cols(b["codes"], CODES)

    y = d["y"][:, jc].astype(np.float32)
    yd = y[dev].astype(bool)

    ge = b["ge_definite"][:, bc].astype(bool)
    fold = b["fold"]

    eq(yd, b["target"][:, bc])

    for patient in np.unique(b["patient_id"]):
        require(
            len(np.unique(
                fold[b["patient_id"] == patient]
            )) == 1,
            "Calibration patient crossover",
        )

    pairs = h["encoder_fusion_seeds"]
    ix = np.flatnonzero((pairs == [43, 43]).all(1)).item()

    scores = h["candidate5_scores"]

    np.testing.assert_allclose(
        expit(h["member_logits"]).mean(0),
        scores,
        atol=1e-12, rtol=1e-12,
    )

    eq(scores[1][:, jc], b["raw_score"][:, bc])

    eq(
        matched(yd, scores[1][:, jc], ge, fold),
        b["tcg_matched"][:, bc],
    )

    print("PASS | Original B1 operating points and member alignment")

    # Replay the frozen candidate member on both permitted splits.
    e = load(ep)

    for k, dk in (
        ("ecg_id", "ids"),
        ("patient_id", "patient"),
        ("fold", "fold"),
        ("offsets", "offsets"),
    ):
        eq(e[k], d[dk])

    d["tokens"] = e["tokens"].astype(np.float32)

    cp = torch.load(
        basep, map_location="cpu", weights_only=True,
    )

    require(
        cp["morphology_sha256"] == before[str(ep)],
        "Encoder hash",
    )

    require(
        int(cp["encoder_seed"]) == 43
        and int(cp["seed"]) == 43,
        "Seed",
    )

    eq(
        np.asarray(cp["codes"], dtype=str),
        h["codes"].astype(str),
    )

    model = r.model_for(
        "category_gate",
        d["groups"]["diagnostic"],
    )

    model.load_state_dict(cp["state_dict"], strict=True)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model.to(device).eval()
    temporal = a.conditioned(d, "dual_original")

    base = []

    with torch.no_grad():
        for i in range(0, len(y), 128):
            ids = np.arange(i, min(i+128, len(y)))

            m, tt, pad = a.batch(
                d, temporal, ids, device,
            )

            base.append(
                r.forward(
                    model, "category_gate", m, tt, pad,
                ).cpu().numpy()
            )

    base = np.concatenate(base)

    np.testing.assert_allclose(
        base[dev],
        h["member_logits"][ix, 0],
        atol=3e-5, rtol=1e-5,
    )

    del model, cp, e

    if device.type == "mps":
        torch.mps.empty_cache()

    tree = ast.parse(source.read_text())

    cls = [
        v for v in ast.walk(tree)
        if isinstance(v, ast.ClassDef)
        and v.name == "Branch"
    ]

    require(len(cls) == 1, "Observable class")

    ns = dict(torch=torch, nn=nn, F=F, math=math, np=np)

    exec(
        compile(
            ast.Module(body=cls, type_ignores=[]),
            str(source), "exec",
        ),
        ns,
    )

    old = ns["Branch"]()

    old.load_state_dict(
        torch.load(
            headp, map_location="cpu", weights_only=True,
        ),
        strict=True,
    )

    old.eval()

    exprs = [compile(
        '((np.arcsinh(z["median_mV"])-z["center"])/z["scale"]).astype(np.float32)',
        "<normalization>", "eval",
    )]

    for v in ast.walk(tree):
        if isinstance(v, ast.Assign) and any(
            isinstance(k, ast.Name) and k.id == "q"
            for k in v.targets
        ):
            names = {
                k.id for k in ast.walk(v.value)
                if isinstance(k, ast.Name)
            }

            if (
                names <= {"np", "z"}
                and "z" in names
                and any(
                    isinstance(k, ast.Constant)
                    and k.value == "median_mV"
                    for k in ast.walk(v.value)
                )
            ):
                exprs.append(compile(
                    ast.Expression(v.value),
                    str(source), "eval",
                ))

    logits = None

    with torch.no_grad():
        for expr in exprs:
            xq = np.asarray(
                eval(expr, dict(np=np, z=q)),
                dtype=np.float32,
            )

            if (
                xq.shape != (len(y), 12, 2)
                or not np.isfinite(xq).all()
            ):
                continue

            pieces = [
                old(torch.from_numpy(
                    np.ascontiguousarray(xq[i:i+128])
                ))[0].numpy()
                for i in range(0, len(y), 128)
            ]

            trial = base+np.concatenate(pieces)

            if np.allclose(
                trial[dev], h["member_logits"][ix, 1],
                atol=3e-5, rtol=1e-5,
            ):
                logits = trial
                break

    require(logits is not None, "Observable normalization replay")

    print("PASS | Frozen H5 member replay, all 71 outputs")

    base = logits[:, jc].astype(np.float32)

    base[dev] = (
        h["member_logits"][ix, 1][:, jc]
        .astype(np.float32)
    )

    v = physical(t)
    x, center, scale = condition(v, train)
    donor = donors(d["patient"], train, dev)

    weight = torch.from_numpy(np.clip(
        (len(train)-y[train].sum(0))/y[train].sum(0),
        1, 25,
    ).astype(np.float32))

    base_t = torch.from_numpy(base)
    y_t = torch.from_numpy(y)

    preds = [h["member_logits"][ix, 1][:, jc].copy()]
    evidence = []

    print("\n=== TRAINING TEMPORAL ATTENTION HEADS ===")
    print("Training ECGs:", len(train))
    print("Development ECGs:", len(dev))
    print("Parameters per head:", sum(
        p.numel() for p in Head().parameters()
    ))

    for name in ARMS[1:]:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED+1000)

        net = Head()

        feat = x if name.startswith("real") else x[donor]
        feat = torch.from_numpy(np.ascontiguousarray(feat))

        opt = torch.optim.AdamW(
            net.parameters(), lr=.003, weight_decay=.01,
        )

        for epoch in range(8):
            net.train()
            order = rng.permutation(train)
            total = 0.

            for i in range(0, len(order), 256):
                ids = order[i:i+256]
                shift, _ = net(feat[ids])

                l = loss_fn(
                    base_t[ids]+shift,
                    y_t[ids],
                    weight,
                    name.endswith("tail"),
                    torch,
                )

                require(torch.isfinite(l).item(), "Nonfinite loss")

                opt.zero_grad(set_to_none=True)
                l.backward()

                nn.utils.clip_grad_norm_(
                    net.parameters(), 1.,
                    error_if_nonfinite=True,
                )

                opt.step()
                total += float(l.detach())*len(ids)

            print(
                name, epoch+1, "/8",
                round(total/len(train), 6),
                flush=True,
            )

        net.eval()

        with torch.no_grad():
            shift, terms = net(feat[dev])

        torch.testing.assert_close(
            shift, terms.sum(-1),
        )

        file = out/(name+".pt")

        torch.save(net.state_dict(), file)

        replay = Head()

        replay.load_state_dict(
            torch.load(
                file, map_location="cpu", weights_only=True,
            ),
            strict=True,
        )

        replay.eval()

        with torch.no_grad():
            torch.testing.assert_close(
                replay(feat[dev])[0], shift,
                rtol=0, atol=0,
            )

        preds.append(preds[0]+shift.numpy())
        evidence.append(terms.numpy())

    preds = np.stack(preds)
    single = expit(preds)

    # Replace only member 43; other four members remain frozen.
    mixed = scores[1][:, jc][None]+(single-single[0:1])/5

    np.savez_compressed(
        out/"predictions.npz",
        ecg_id=h["ecg_id"],
        patient_id=h["patient_id"],
        codes=CODES,
        target=yd,
        arms=ARMS,
        member_logits=preds,
        mixed_scores=mixed,
        physical=v[dev],
        features=FEATURES,
        center=center,
        scale=scale,
        donor_ecg=d["ids"][donor[dev]],
        terms=np.stack(evidence),
        fold=fold,
        ge=ge,
    )

    with (out/"metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)

        w.writerow([
            "system", "arm", "code", "AUROC", "AP",
            "pAUC_01", "pAUC_02", "sensitivity", "specificity",
        ])

        for system, arr in (
            ("member43", single),
            ("one_of_five", mixed),
        ):
            print("\n===", system, "===")
            print("Arm Code AUROC AP pAUC01 pAUC02 Sens Spec")

            for name, p in zip(ARMS, arr):
                rs = rates(
                    yd, matched(yd, p, ge, fold),
                )

                for j, c in enumerate(CODES):
                    yy = yd[:, j]
                    ss = p[:, j]

                    vals = [
                        roc_auc_score(yy, ss),
                        average_precision_score(yy, ss),
                        roc_auc_score(yy, ss, max_fpr=.01),
                        roc_auc_score(yy, ss, max_fpr=.02),
                        *rs[:, j],
                    ]

                    w.writerow([system, name, c, *vals])
                    print(name, c, *np.round(vals, 5))

    print("\n=== GE | REFERENCE OPERATING POINTS ===")

    for c, rs in zip(CODES, rates(yd, ge).T):
        print(c, *np.round(rs, 5))

    stats(yd, h["patient_id"], single, out)

    require(
        before == {p: digest(p) for p in before},
        "Input modified",
    )

    (out/"manifest.json").write_text(json.dumps(
        dict(
            status="development_pilot",
            inputs=before,
            outputs={
                p.name: digest(p)
                for p in out.iterdir()
                if p.suffix in (".npz", ".pt", ".csv")
            },
            seed=SEED,
            arms=ARMS,
            primary="AFIB/STACH member43 standardized pAUC FPR .01",
            bootstrap="2000 patient draws, six simultaneous contrasts",
        ),
        indent=2,
    )+"\n")

    print("PASS | Frozen checkpoints and inputs unchanged")
    print("PASS | Train folds 1-7; development fold 8 only")
    print("DONE |", out)


if __name__ == "__main__":
    numerical_tests()

    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
