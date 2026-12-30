import ast
import gc
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

runs = Path.home()/"tcg-runs"

pilot = runs/"u12ab.1MLts2"
previous = runs/"u11c2r.2hi92b/replication"
h5 = runs/"r2c3h5.bHWvfx"

sys.path.insert(0, str(pilot))

import u12b as a
from u12a import sha, require


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def verify(folder):
    m = json.loads(
        (folder/"manifest.json").read_text()
    )

    for k, v in m["outputs"].items():
        require(
            sha(folder/k) == v,
            f"Output hash: {folder/k}"
        )

    for k, v in m["inputs"].items():
        require(
            sha(k) == v,
            f"Input hash: {k}"
        )

    return m


def transform(text):
    tree = a.patch(text)

    class Rebind(ast.NodeTransformer):
        count = 0

        def visit_Attribute(self, n):
            if (
                isinstance(n.value, ast.Name)
                and n.value.id == "out"
                and n.attr == "parent"
            ):
                self.count += 1

                return ast.copy_location(
                    ast.Name(
                        id="ATRIAL_ROOT",
                        ctx=ast.Load()
                    ),
                    n
                )

            return self.generic_visit(n)

    v = Rebind()
    tree = v.visit(tree)

    require(
        v.count == 3,
        f"Unexpected atrial root interface: {v.count}"
    )

    return ast.fix_missing_locations(tree)


def stats(c, y, patient, prob, out):
    refs = [0,4,1]

    plans = [
        c["plan"](y, p[:,0])
        for p in prob
    ]

    def evaluate(w):
        v = np.stack([
            c["partial"](w,p,.01)
            for p in plans
        ], axis=1)

        return v[:,3:4] - v[:,refs]

    point = evaluate(np.ones((1,len(y))))[0]

    _, ix = np.unique(
        patient,
        return_inverse=True
    )

    n = ix.max()+1

    rng = np.random.default_rng(20270108)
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
            print("Bootstrap", (i+1)*50, "/5000", flush=True)

    draws = np.concatenate(draws)
    se = draws.std(0,ddof=1)

    z = np.divide(
        draws-point,se,
        out=np.zeros_like(draws),
        where=se > 0
    )

    crit = np.quantile(
        np.max(abs(z),axis=1),.95
    )

    lo = point-crit*se
    hi = point+crit*se

    print("\n=== AFIB | FOUR NON-PILOT MEMBERS | pAUC01 ===")

    for i,r in enumerate(refs):
        print(
            "real_tail minus",
            a.ARMS[r],
            *np.round([point[i],lo[i],hi[i]],6)
        )

    np.savez_compressed(
        out/"bootstrap.npz",
        references=[a.ARMS[r] for r in refs],
        difference=point,
        lower=lo,
        upper=hi,
        draws=draws
    )

    return bool(np.all(lo[:2] > 0))


def main(out):
    pm = verify(pilot/"pilot")
    prev = verify(previous)

    hmanifest = json.loads(
        (h5/"candidate_manifest.json").read_text()
    )

    require(
        sha(h5/"candidate_scores.npz")
        == hmanifest["prediction_sha256"],
        "H5 hash"
    )

    require(
        sha(a.SOURCE) == pm["source_sha256"],
        "C1 source hash"
    )

    require(
        sha(pilot/"atrial.npz")
        == "bfe1e6250fd3fe0dbd3b0ddabe25c3d627af2a9e6ec285e2c5e59f9e078ea836",
        "Atrial hash"
    )

    p = load(pilot/"pilot/predictions.npz")
    h = load(h5/"candidate_scores.npz")
    st = load(previous/"ensemble.npz")

    jc = np.array([
        np.flatnonzero(
            h["codes"].astype(str) == code
        ).item()
        for code in a.CODES
    ])

    eq = np.testing.assert_array_equal

    eq(p["codes"],a.CODES)
    eq(p["arms"],a.ARMS)
    eq(p["target"],h["target"][:,jc])

    eq(h["ecg_id"],p["ecg_id"])
    eq(h["patient_id"],p["patient_id"])

    eq(st["ecg_id"],h["ecg_id"])
    eq(st["patient_id"],h["patient_id"])

    eq(st["original71"],h["candidate5_scores"][1])
    eq(st["codes71"],h["codes"])
    eq(st["target71"],h["target"])

    jst = np.flatnonzero(
        h["codes"].astype(str) == "STACH"
    ).item()

    eq(
        np.delete(st["candidate71"],jst,axis=1),
        np.delete(st["original71"],jst,axis=1)
    )

    pairs = [
        (42,43),
        (44,44),
        (45,45),
        (46,46)
    ]

    sources = {}

    for enc,fus in pairs:
        source = previous/f"member{enc}/experiment.py"

        require(
            sha(source)
            == prev["outputs"][str(source.relative_to(previous))],
            "C2R source hash"
        )

        tree = transform(source.read_text())

        compile(tree,str(source),"exec")

        sources[enc] = (source,tree)

    print("PASS | U12 pilot, STACH candidate and all four C2R interfaces")

    def check(z,enc,fus):
        for k in (
            "ecg_id","patient_id","codes","target",
            "arms","features","physical","center",
            "scale","donor_ecg","fold","ge"
        ):
            eq(z[k],p[k])

        ix = np.flatnonzero(
            (h["encoder_fusion_seeds"] == [enc,fus]).all(1)
        ).item()

        eq(
            z["member_logits"][0],
            h["member_logits"][ix,1][:,jc]
        )

        require(
            np.isfinite(z["member_logits"]).all(),
            "Invalid logits"
        )

    check(p,43,43)

    preds = []

    for enc,fus in pairs:
        print("\n=== REPLICATION",enc,fus,"===")

        target = out/f"member{enc}"
        target.mkdir()

        source,tree = sources[enc]

        patched = target/"experiment.py"
        patched.write_text(ast.unparse(tree)+"\n")

        ns = {
            "__name__":"u12_replication",
            "__file__":str(patched),
            "ATRIAL_ROOT":pilot
        }

        exec(
            compile(tree,str(patched),"exec"),
            ns
        )

        ns.update(
            CODES=a.CODES,
            FEATURES=a.FEATURES,
            ARMS=a.ARMS,
            architecture=a.architecture,
            condition=a.condition,
            torch_tests=a.torch_tests,
            load_atrial=a.load_atrial
        )

        a.ns = ns
        ns["main"](target)

        m = json.loads(
            (target/"manifest.json").read_text()
        )

        m.update(
            primary="deferred AFIB replication",
            bootstrap="not run per member",
            source_sha256=sha(source),
            encoder_seed=enc,
            fusion_seed=fus
        )

        (target/"manifest.json").write_text(
            json.dumps(m,indent=2)+"\n"
        )

        verify(target)

        z = load(target/"predictions.npz")
        check(z,enc,fus)

        preds.append(z["member_logits"])

        del z
        gc.collect()

    nonpilot = expit(np.stack(preds)).mean(0)

    five = expit(
        np.stack([p["member_logits"],*preds])
    ).mean(0)

    np.testing.assert_allclose(
        five[0],
        h["candidate5_scores"][1][:,jc],
        rtol=1e-12,
        atol=1e-12
    )

    y = p["target"].astype(bool)
    ge = p["ge"].astype(bool)

    for title,arr in (
        ("FOUR NON-PILOT",nonpilot),
        ("FIVE",five)
    ):
        print("\n===",title,"===")

        for name,s in zip(a.ARMS,arr):
            d = ns["matched"](
                y,s,ge,p["fold"]
            )

            for j,code in enumerate(a.CODES):
                yy = y[:,j]

                metrics = [
                    roc_auc_score(yy,s[:,j]),
                    average_precision_score(yy,s[:,j]),
                    roc_auc_score(yy,s[:,j],max_fpr=.01)
                ]

                print(
                    name,code,
                    *np.round(metrics,6),
                    "TP",int((yy&d[:,j]).sum()),
                    "FP",int((~yy&d[:,j]).sum())
                )

    gate = stats(
        ns,y[:,0],p["patient_id"],nonpilot,out
    )

    print("AFIB replication gate:",gate)

    # Preserve the previously validated STACH candidate.
    full = st["candidate71"].copy()

    if gate:
        full[:,jc[0]] = five[3,:,0]

    eq(
        np.delete(full,jc[0],axis=1),
        np.delete(st["candidate71"],jc[0],axis=1)
    )

    eq(full[:,jst],st["candidate71"][:,jst])

    np.savez_compressed(
        out/"ensemble.npz",
        ecg_id=p["ecg_id"],
        patient_id=p["patient_id"],
        codes=a.CODES,
        codes71=h["codes"],
        target71=h["target"],
        candidate71=full,
        original71=h["candidate5_scores"][1],
        prior_stach_candidate71=st["candidate71"],
        nonpilot_probabilities=nonpilot,
        five_probabilities=five,
        member_pairs=np.array([(43,43),*pairs]),
        gate=gate
    )

    (out/"manifest.json").write_text(
        json.dumps(dict(
            status="development_replication",
            gate=gate,
            primary=(
                "AFIB standardized pAUC FPR .01, "
                "four nonpilot members; "
                "jointly adjusted contrasts"
            ),
            inputs={
                str(pilot/"pilot/manifest.json"):
                    sha(pilot/"pilot/manifest.json"),
                str(previous/"manifest.json"):
                    sha(previous/"manifest.json")
            },
            outputs={
                str(f.relative_to(out)):sha(f)
                for f in out.rglob("*")
                if f.is_file()
                and f.suffix in (
                    ".npz",".py",".pt",".json",".csv"
                )
            }
        ),indent=2)+"\n"
    )

    print("PASS | STACH and all non-AFIB predictions unchanged")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
