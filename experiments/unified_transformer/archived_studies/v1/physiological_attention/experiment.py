import ast
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path.home() / "tcg"
RUNS = Path.home() / "tcg-runs"
OUT = Path(sys.argv[1])

SOURCE = RUNS / "u11c1.J1007V/experiment.py"
EVIDENCE = ROOT / "results/unified_transformer/physiological_evidence_v1"
H4 = RUNS / "r2c3h34.QNcXZ6/H4_43_predictions.npz"
H5 = RUNS / "r2c3h5.bHWvfx/candidate_manifest.json"
CANDIDATE = RUNS / "u12c.BGbalJ/ensemble.npz"

CODES = ["LVH", "VCLVH", "INVT", "LOWT", "LAO/LAE", "LVOLT"]
PRIMARY = 4
SEED = 20270113
ARMS = ["frozen", "real", "permuted", "qrs_only"]

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load_replay():
    # Reuse the verified H5 inference prefix without retraining old heads.
    tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))

    main = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )

    marker = "Frozen H5 member replay, all 71 outputs"

    targets = [
        n for n in ast.walk(main)
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and any(
            isinstance(c, ast.Constant)
            and isinstance(c.value, str)
            and marker in c.value
            for c in ast.walk(n.value)
        )
    ]

    require(len(targets) == 1, "Unique replay boundary not found")

    class StopAtReplay(ast.NodeTransformer):
        def visit_Expr(self, node):
            if node is targets[0]:
                return [
                    node,
                    ast.copy_location(
                        ast.Return(value=ast.Call(
                            func=ast.Name(id="locals", ctx=ast.Load()),
                            args=[],
                            keywords=[]
                        )),
                        node
                    )
                ]
            return node

    tree = ast.fix_missing_locations(StopAtReplay().visit(tree))

    namespace = {
        "__name__": "_u13b_replay",
        "__file__": str(SOURCE)
    }

    exec(compile(tree, str(SOURCE), "exec"), namespace)

    local = namespace["main"](OUT / "replay")

    require(
        isinstance(local, dict) and "d" in local,
        "Frozen replay incomplete"
    )

    d = local["d"]
    n = len(d["ids"])
    dev = d["dev"]

    # Independently identify the archived member-43 predictions.
    refs = []

    with np.load(H4, allow_pickle=False) as z:
        for key in z.files:
            try:
                arr = z[key]
            except ValueError as exc:
                if "Object arrays cannot be loaded" in str(exc):
                    continue
                raise

            if arr.dtype.kind != "f":
                continue

            if arr.shape == (len(dev), 71):
                refs.append((key, arr))
            elif arr.ndim == 3:
                for axis in range(3):
                    moved = np.moveaxis(arr, axis, 0)
                    if moved.shape[1:] == (len(dev), 71):
                        refs.extend(
                            (f"{key}[{i}]", p)
                            for i, p in enumerate(moved)
                        )

    require(refs, "No archived 71-statement matrices")

    def array(v):
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()

        return v if isinstance(v, np.ndarray) else None

    anchors = {
        "AFIB": (0.98275, 0.77992),
        "STACH": (0.98823, 0.78265),
        "SBRAD": (0.97291, 0.61344),
        "PAC": (0.92505, 0.16954)
    }

    choices = []

    for name, val in local.items():
        arr = array(val)

        if arr is None and isinstance(val, (list, tuple)) and val:
            parts = [array(v) for v in val]

            if (
                all(
                    p is not None and p.ndim == 2 and p.shape[1] == 71
                    for p in parts
                )
                and sum(len(p) for p in parts) == n
            ):
                arr = np.concatenate(parts, axis=0)

        if arr is None or arr.shape != (n, 71):
            continue

        if arr.dtype.kind != "f" or not np.isfinite(arr).all():
            continue

        if arr.min() >= 0 and arr.max() <= 1:
            continue

        pred = expit(arr[dev])
        matched = []

        for label, ref in refs:
            rp = (
                ref if ref.min() >= 0 and ref.max() <= 1
                else expit(ref)
            )

            if np.allclose(pred, rp, rtol=2e-6, atol=2e-6):
                matched.append(label)

        if not matched:
            continue

        ok = True

        for code, expected in anchors.items():
            j = list(d["codes"]).index(code)
            y = d["y"][dev, j]

            got = [
                roc_auc_score(y, pred[:, j]),
                average_precision_score(y, pred[:, j])
            ]

            ok &= np.allclose(got, expected, atol=1e-5, rtol=0)

        if ok:
            choices.append((name, matched, arr))

    require(choices, "No independently verified full-cohort H5 logits")

    for _, _, arr in choices[1:]:
        np.testing.assert_array_equal(arr, choices[0][2])

    name, matched, logits = choices[0]

    print("PASS | Independent member-43 replay:", name, matched)

    result = {
        k: np.array(d[k], copy=True)
        for k in ("ids", "patient", "fold", "codes", "y", "train", "dev")
    }

    result["logits"] = logits.astype(np.float32, copy=True)

    return result

class Head(nn.Module):
    def __init__(self, k):
        super().__init__()

        self.query = nn.Parameter(torch.randn(k, 16) * .1)
        self.key = nn.Parameter(torch.randn(36, 16) * .1)
        self.value_key = nn.Linear(1, 16, bias=False)
        self.coef = nn.Parameter(torch.zeros(k, 36))

    def forward(self, x, mask):
        x = x.reshape(-1, 36)
        mask = mask.reshape(-1, 36)

        x = x.masked_fill(~mask, 0.)

        keys = self.key[None] + self.value_key(x[..., None])

        weights = (
            torch.einsum("kd,btd->bkt", self.query, keys) / 4.
        )

        weights = weights.masked_fill(~mask[:, None], -1e9)
        weights = weights.softmax(-1) * mask[:, None]

        terms = weights * x[:, None] * self.coef[None]

        return terms.sum(-1), terms.reshape(-1, len(CODES), 12, 3)

def donor_map(patient, train, dev):
    result = np.arange(len(patient))
    rng = np.random.default_rng(SEED)

    for split in (train, dev):
        order = split[rng.permutation(len(split))]

        for shift in range(1, len(order)):
            donor = np.roll(order, shift)

            if np.all(patient[order] != patient[donor]):
                result[order] = donor
                break
        else:
            raise RuntimeError("No patient-disjoint permutation")

        require(set(result[split]) == set(split), "Donor split mismatch")

        require(
            np.all(patient[result[split]] != patient[split]),
            "Same-patient donor"
        )

    return result

def metric_plan(y, score):
    order = np.argsort(-score, kind="stable")
    yy = y[order].astype(float)

    ends = np.r_[
        np.flatnonzero(np.diff(score[order]) != 0),
        len(y)-1
    ]

    def evaluate(w):
        ww = w[order]

        tp = np.cumsum(ww * yy)[ends]
        fp = np.cumsum(ww * (1-yy))[ends]

        p, n = tp[-1], fp[-1]

        if min(p, n) <= 0:
            return np.array([np.nan, np.nan])

        t, f = np.r_[0., tp], np.r_[0., fp]

        auc = np.sum(
            np.diff(f) * (t[:-1] + t[1:]) * .5
        ) / (p*n)

        precision = np.divide(
            tp, tp+fp,
            out=np.zeros_like(tp),
            where=(tp+fp)>0
        )

        ap = np.sum(np.diff(t) * precision) / p

        return np.array([auc, ap])

    return evaluate

def tests():
    rng = np.random.default_rng(42)

    for _ in range(100):
        y = rng.integers(0, 2, 100)
        x = rng.integers(0, 10, 100)
        w = rng.integers(0, 4, 100)

        np.testing.assert_allclose(
            metric_plan(y, x)(w),
            [
                roc_auc_score(y, x, sample_weight=w),
                average_precision_score(y, x, sample_weight=w)
            ],
            atol=1e-12
        )

    torch.manual_seed(SEED)

    h = Head(len(CODES))
    x = torch.randn(4, 12, 3)
    m = torch.ones_like(x, dtype=torch.bool)

    effect, terms = h(x, m)

    torch.testing.assert_close(
        effect, torch.zeros_like(effect), rtol=0, atol=0
    )

    with torch.no_grad():
        h.coef.normal_()

    m[:, 3, 1] = False

    effect, terms = h(x, m)

    torch.testing.assert_close(effect, terms.sum((2, 3)))

    altered = x.clone()
    altered[:, 3, 1] = 99.

    torch.testing.assert_close(
        h(altered, m)[0], effect, rtol=0, atol=0
    )

    effect.sum().backward()

    require(
        all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in h.parameters()
        ),
        "Invalid gradients"
    )

    print("PASS | 100 weighted metric checks")
    print("PASS | Zero identity, additivity, mask isolation and gradients")

def main():
    tests()

    receipt = json.loads((EVIDENCE / "manifest.json").read_text())
    h5 = json.loads(H5.read_text())

    require(receipt["status"] == "completed", "Incomplete U13-A")

    require(
        digest(H4) == h5["score_input_hashes"][str(H4)],
        "H4 reference hash"
    )

    feature = EVIDENCE / "physiological_features.npz"

    require(
        digest(feature) == receipt["outputs"][feature.name],
        "U13-A hash"
    )

    require(
        digest(CANDIDATE) == receipt["inputs"][str(CANDIDATE)],
        "U12-C hash"
    )

    inputs = [
        SOURCE, H4, H5, feature, CANDIDATE,
        EVIDENCE / "manifest.json"
    ]

    member = next(
        m for m in h5["members"]
        if (m["encoder"], m["fusion"]) == (43, 43)
    )

    for key in ("base", "observable"):
        p = Path(member[key])

        require(
            digest(p) == member[key+"_sha256"],
            "Member checkpoint changed"
        )

        inputs.append(p)

    before = {str(p): digest(p) for p in inputs}

    d = load_replay()

    gc.collect()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    train, dev = d["train"], d["dev"]

    require(set(d["fold"]) == set(range(1, 9)), "Fold leakage")
    require((len(train), len(dev)) == (15239, 2173), "Cohort sizes")

    require(
        not np.intersect1d(d["patient"][train], d["patient"][dev]).size,
        "Patient leakage"
    )

    with np.load(feature, allow_pickle=False) as z:
        for a, b in (
            ("ecg_id", "ids"),
            ("patient_id", "patient"),
            ("fold", "fold")
        ):
            np.testing.assert_array_equal(z[a], d[b])

        x = z["normalized"].astype(np.float32)
        mask = z["observed"].astype(bool)

    require(x.shape == mask.shape == (17412, 12, 3), "Feature dimensions")
    require(np.isfinite(x).all(), "Nonfinite features")

    with np.load(CANDIDATE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["codes71"], d["codes"])
        np.testing.assert_array_equal(z["ecg_id"], d["ids"][dev])
        np.testing.assert_array_equal(z["target71"], d["y"][dev])

    ix = np.array([list(d["codes"]).index(c) for c in CODES])

    base = torch.tensor(d["logits"][:, ix])
    y = torch.tensor(d["y"][:, ix], dtype=torch.float32)

    weight = (
        (len(train)-y[train].sum(0)) / y[train].sum(0)
    ).clamp(1., 25.)

    donor = donor_map(d["patient"], train, dev)

    logits = [base[dev].numpy()]
    evidence = {}

    for arm in ARMS[1:]:
        print("\n=== TRAINING", arm, "===")

        f, m = x.copy(), mask.copy()

        if arm == "permuted":
            f, m = f[donor], m[donor]
        elif arm == "qrs_only":
            m[:, :, 1:] = False
            f[:, :, 1:] = 0

        xt, mt = torch.from_numpy(f), torch.from_numpy(m)

        torch.manual_seed(SEED)

        net = Head(len(CODES))
        rng = np.random.default_rng(SEED)

        opt = torch.optim.AdamW(
            net.parameters(), lr=.003, weight_decay=.01
        )

        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)

        for epoch in range(8):
            net.train()
            order = rng.permutation(train)
            total = 0.

            for start in range(0, len(order), 256):
                ii = order[start:start+256]

                shift, _ = net(xt[ii], mt[ii])
                loss = loss_fn(base[ii] + shift, y[ii])

                require(torch.isfinite(loss).item(), "Nonfinite loss")

                opt.zero_grad(set_to_none=True)
                loss.backward()

                nn.utils.clip_grad_norm_(
                    net.parameters(), 1., error_if_nonfinite=True
                )

                opt.step()
                total += loss.item() * len(ii)

            print(epoch+1, "/8", round(total/len(train), 7), flush=True)

        net.eval()

        with torch.no_grad():
            shift, terms = net(xt[dev], mt[dev])

            torch.testing.assert_close(shift, terms.sum((2, 3)))

            score = (base[dev] + shift).numpy()

        logits.append(score)
        evidence[arm] = terms.numpy()

        p = OUT / (arm+".pt")
        torch.save(net.state_dict(), p)

        clone = Head(len(CODES))

        clone.load_state_dict(
            torch.load(p, map_location="cpu", weights_only=True)
        )

        with torch.no_grad():
            torch.testing.assert_close(
                clone(xt[dev], mt[dev])[0],
                shift, atol=0, rtol=0
            )

        print("PASS | Restricted checkpoint replay and signed evidence")

    scores = np.asarray(logits)
    yy = y[dev].numpy()

    rows = []

    for i, arm in enumerate(ARMS):
        for j, code in enumerate(CODES):
            rows.append(dict(
                arm=arm,
                code=code,
                AUROC=roc_auc_score(yy[:, j], scores[i, :, j]),
                AP=average_precision_score(yy[:, j], scores[i, :, j]),
                positive_patients=len(
                    np.unique(d["patient"][dev][yy[:, j] == 1])
                )
            ))

    metrics = pd.DataFrame(rows)

    print("\n=== U13-B | NATIVE DIAGNOSIS RESULTS ===")
    print(metrics.round(6).to_string(index=False))

    plans = [
        [
            metric_plan(yy[:, j], scores[i, :, j])
            for j in range(PRIMARY)
        ]
        for i in range(len(ARMS))
    ]

    def contrast(w):
        values = np.array([
            [p(w) for p in arm] for arm in plans
        ])

        macros = values.mean(1)

        return np.r_[
            np.concatenate([
                macros[1]-macros[i] for i in (0, 2, 3)
            ]),
            (values[1, 2:4]-values[3, 2:4]).mean(0)
        ]

    point = contrast(np.ones(len(dev)))

    _, inv = np.unique(d["patient"][dev], return_inverse=True)

    n = inv.max()+1
    rng = np.random.default_rng(SEED+1)

    draws = []

    for b in range(5000):
        w = np.bincount(rng.integers(n, size=n), minlength=n)[inv]

        v = contrast(w)

        if np.isfinite(v).all():
            draws.append(v)

        if (b+1) % 1000 == 0:
            print("Bootstrap", b+1, "/5000", flush=True)

    require(len(draws) >= 4950, "Insufficient valid bootstrap draws")

    draws = np.asarray(draws)
    se = draws.std(0, ddof=1)
    denom = np.where(se > 0, se, 1.)

    crit = np.quantile(
        np.max(np.abs((draws-point)/denom), axis=1), .95
    )

    labels = [
        "primary real-frozen",
        "primary real-permuted",
        "primary real-qrs_only",
        "T-wave real-qrs_only"
    ]

    contrasts = pd.DataFrame([
        dict(
            contrast=label,
            metric=metric,
            difference=point[k],
            lower=point[k]-crit*se[k],
            upper=point[k]+crit*se[k]
        )
        for k, (label, metric) in enumerate(
            (l, m) for l in labels for m in ("AUROC", "AP")
        )
    ])

    print("\n=== SIMULTANEOUS EXPLORATORY CONTRASTS ===")
    print(contrasts.round(6).to_string(index=False))

    print("\n=== MEAN ABSOLUTE SIGNED TERMS | QRS / P / T ===")

    for j, code in enumerate(CODES):
        print(
            code,
            np.abs(evidence["real"][:, j]).mean((0, 1)).round(6).tolist()
        )

    metrics.to_csv(OUT / "statement_metrics.csv", index=False)
    contrasts.to_csv(OUT / "paired.csv", index=False)

    np.savez_compressed(
        OUT / "development.npz",
        ecg_id=d["ids"][dev],
        patient_id=d["patient"][dev],
        codes=np.array(CODES),
        target=yy,
        arms=np.array(ARMS),
        logits=scores,
        real_terms=evidence["real"],
        permuted_terms=evidence["permuted"],
        qrs_only_terms=evidence["qrs_only"]
    )

    require(
        all(digest(p) == before[str(p)] for p in inputs),
        "Frozen input changed"
    )

    (OUT / "manifest.json").write_text(json.dumps(dict(
        status="completed",
        inputs=before,
        outputs={
            p.name: digest(p)
            for p in OUT.iterdir() if p.is_file()
        },
        encoder_seed=43,
        fusion_seed=43,
        seed=SEED,
        primary=CODES[:PRIMARY],
        exploratory=CODES[PRIMARY:],
        arms=ARMS,
        bootstraps=len(draws)
    ), indent=2)+"\n")

    print("PASS | Original candidate and source artifacts unchanged")
    print("PASS | Folds 1-7 training; fold 8 development only")
    print("DONE |", OUT)

if __name__ == "__main__":
    main()
