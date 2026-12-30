import ast
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from u12a import LEADS, FEATURES, require, sha

CODES = ["AFIB","PAC","1AVB","LAO/LAE"]

ARMS = [
    "frozen",
    "real_bce",
    "permuted_bce",
    "real_tail",
    "permuted_tail"
]

SOURCE = Path.home()/"tcg-runs/u11c1.J1007V/experiment.py"


def patch(source):
    # Reuse C1's established replay, training and checkpoint machinery.
    tree = ast.parse(source)

    main = next(
        n for n in tree.body
        if isinstance(n,ast.FunctionDef) and n.name == "main"
    )

    seen = {"v":0,"inputs":0}
    body = []

    for n in main.body:
        if (
            isinstance(n,ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0],ast.Name)
        ):
            name = n.targets[0].id

            if (
                name == "v"
                and isinstance(n.value,ast.Call)
                and isinstance(n.value.func,ast.Name)
                and n.value.func.id == "physical"
            ):
                body.extend(ast.parse(
                    "v=load_atrial(out.parent,t)"
                ).body)

                seen["v"] += 1
                continue

            if name == "inputs" and isinstance(n.value,ast.List):
                body.append(n)

                body.extend(ast.parse(
                    'inputs.extend([out.parent/"atrial.npz",'
                    'out.parent/"atrial_manifest.json"])'
                ).body)

                seen["inputs"] += 1
                continue

        body.append(n)

    require(
        seen == {"v":1,"inputs":1},
        f"Unexpected C1 interface {seen}"
    )

    main.body = body

    return ast.fix_missing_locations(tree)


def load_atrial(path,t):
    p = path/"atrial.npz"
    m = json.loads(
        (path/"atrial_manifest.json").read_text()
    )

    require(sha(p) == m["output_sha256"],"Atrial archive hash")

    for k,expected in m["inputs"].items():
        require(sha(k) == expected,f"Atrial input {k}")

    with np.load(p,allow_pickle=False) as z:
        for k in (
            "ecg_id","patient_id","fold",
            "offsets","qrs_samples"
        ):
            np.testing.assert_array_equal(z[k],t[k])

        np.testing.assert_array_equal(z["leads"],LEADS)
        np.testing.assert_array_equal(z["features"],FEATURES)

        v = z["record_values"].astype(np.float64)

    require(
        v.shape == (len(t["ecg_id"]),12,8),
        "Atrial feature shape"
    )

    return v


def condition(v,train):
    center = np.nanmedian(v[train],axis=0)

    scale = (
        np.nanquantile(v[train],.75,axis=0)
        - np.nanquantile(v[train],.25,axis=0)
    )

    scale = np.where(
        scale > 1e-8,scale,np.nanstd(v[train],axis=0)
    )

    require(
        np.isfinite(center).all()
        and np.isfinite(scale).all(),
        "Normalization support"
    )

    scale = np.where(scale > 1e-8,scale,1.)

    valid = np.isfinite(v)

    z = np.arcsinh(
        (np.where(valid,v,center)-center)/scale
    )

    x = np.stack([z,~valid],axis=-1).astype(np.float32)

    require(np.isfinite(x).all(),"Nonfinite conditioned features")

    return x,center,scale


def architecture(torch):
    nn = torch.nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()

            self.lead = nn.Parameter(
                torch.randn(12,16)*.1
            )

            self.feature = nn.Parameter(
                torch.randn(8,16)*.1
            )

            self.key = nn.Linear(2,16,bias=False)

            self.query = nn.Parameter(
                torch.randn(4,16)*.1
            )

            self.coeff = nn.Parameter(
                torch.zeros(4,96,3)
            )

        def forward(self,x):
            x = x.reshape(-1,96,2)
            z,missing = x.unbind(-1)

            identity = (
                self.lead[:,None]+self.feature[None,:]
            ).reshape(96,16)

            key = torch.tanh(self.key(x)+identity)

            weights = torch.softmax(
                torch.einsum(
                    "bfi,ci->bcf",key,self.query
                )/4.,
                dim=-1
            )

            basis = torch.stack([
                z.clamp_min(0),
                (-z).clamp_min(0),
                missing
            ],dim=-1)

            terms = weights*torch.einsum(
                "bfk,cfk->bcf",basis,self.coeff
            )

            return terms.sum(-1),terms

    return Head


def torch_tests(torch,Head):
    x = torch.randn(12,12,8,2)
    x[...,1] = 0
    x[0,:,:,1] = 1
    x[0,:,:,0] = 0

    h = Head()
    z,t = h(x)

    require(t.shape == (12,4,96),"Evidence shape")

    require(
        torch.equal(z,torch.zeros_like(z)),
        "Initial identity"
    )

    torch.testing.assert_close(z,t.sum(-1))

    y = (
        torch.arange(12)[:,None]%3 == 0
    ).float().expand(12,4)

    ns["loss_fn"](
        z,y,torch.ones(4),True,torch
    ).backward()

    require(
        all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in h.parameters()
        ),
        "Finite gradients"
    )

    torch.optim.AdamW(h.parameters(),lr=.003).step()

    z,t = h(x)

    require(
        torch.isfinite(z).all() and z.abs().max() > 0,
        "Learnable evidence"
    )

    torch.testing.assert_close(z,t.sum(-1))

    print("PASS | Initial identity, missingness, additive evidence, finite gradients")


def stats(y,patient,pred,out):
    # PAC uses a wider FPR region encompassing GE's operating point.
    refs = [0,4,1]
    cutoffs = [.01,.05]

    plans = [
        [ns["plan"](y[:,j],p[:,j]) for j in range(2)]
        for p in pred
    ]

    def evaluate(w):
        vals = np.stack([
            np.stack([
                ns["partial"](w,p,m)
                for p,m in zip(pair,cutoffs)
            ],axis=1)
            for pair in plans
        ],axis=1)

        return vals[:,3:4,:]-vals[:,refs,:]

    point = evaluate(np.ones((1,len(y))))[0]

    _,ix = np.unique(patient,return_inverse=True)
    n = ix.max()+1

    rng = np.random.default_rng(20270107)
    draws = []

    for _ in range(40):
        w = np.stack([
            np.bincount(
                rng.integers(n,size=n),minlength=n
            )
            for _ in range(50)
        ])[:,ix]

        draws.append(evaluate(w))

    draws = np.concatenate(draws)
    se = draws.std(0,ddof=1)

    z = np.divide(
        draws-point,se,
        out=np.zeros_like(draws),
        where=se > 0
    )

    critical = np.quantile(
        np.max(abs(z),axis=(1,2)),.95
    )

    lo = point-critical*se
    hi = point+critical*se

    print("\n=== U12-B | EXPLORATORY PAIRED pAUC ===")

    for i,r in enumerate(refs):
        for j,c in enumerate(CODES[:2]):
            print(
                c,"max_fpr",cutoffs[j],
                "real_tail minus",ARMS[r],
                *np.round([point[i,j],lo[i,j],hi[i,j]],6)
            )

    np.savez_compressed(
        out/"bootstrap.npz",
        codes=CODES[:2],
        max_fpr=cutoffs,
        references=[ARMS[r] for r in refs],
        draws=draws,
        difference=point,
        lower=lo,
        upper=hi
    )


def prepare(source):
    tree = patch(source.read_text())

    env = {
        "__name__":"u12_pilot",
        "__file__":str(source)
    }

    exec(compile(tree,str(source),"exec"),env)

    env.update(
        CODES=CODES,
        FEATURES=FEATURES,
        ARMS=ARMS,
        architecture=architecture,
        condition=condition,
        torch_tests=torch_tests,
        stats=stats,
        load_atrial=load_atrial
    )

    return env


if __name__ == "__main__":
    ns = prepare(SOURCE)

    ns["numerical_tests"]()

    rng = np.random.default_rng(72)

    for _ in range(100):
        y = np.r_[np.zeros(180,bool),np.ones(20,bool)]
        p = rng.integers(0,35,len(y))
        w = rng.integers(1,5,len(y))

        np.testing.assert_allclose(
            ns["partial"](w[None],ns["plan"](y,p),.05)[0],
            roc_auc_score(
                y,p,sample_weight=w,max_fpr=.05
            ),
            atol=1e-12
        )

    print("PASS | PAC 5%-FPR weighted metric tests")

    import torch

    torch_tests(torch,architecture(torch))

    print("PASS | Frozen C1 source interface")

    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
        source_before = sha(SOURCE)

        ns["main"](out)

        require(
            sha(SOURCE) == source_before,
            "C1 source changed"
        )

        p = out/"manifest.json"
        m = json.loads(p.read_text())

        m.update(
            primary="AFIB pAUC FPR .01; PAC pAUC FPR .05; member43",
            secondary=["1AVB","LAO/LAE"],
            source_sha256=source_before,
            evidence_tokens=[
                f"{l}:{f}" for l in LEADS for f in FEATURES
            ]
        )

        p.write_text(json.dumps(m,indent=2)+"\n")

        print("PASS | Atrial experiment manifest and token mapping")
