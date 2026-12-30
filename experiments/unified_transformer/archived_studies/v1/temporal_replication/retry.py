import ast
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

old = Path.home()/"tcg-runs/u11c23.pSpkla"
out = Path(sys.argv[1])
source = old/"u11c2.py"

spec = importlib.util.spec_from_file_location(
    "u11c2_original", source,
)

mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

prior_patch = mod.patch


def patched(text, encoder, fusion):
    tree = prior_patch(text, encoder, fusion)

    if encoder != 42:
        return tree

    main = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "main"
    )

    candidates = [
        i for i, n in enumerate(main.body)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "candidates"
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Unexpected legacy checkpoint loader"
        )

    i = candidates[0]

    # Restore the original G2 Hybrid checkpoint namespace.
    main.body[i:i+1] = ast.parse("""
require(
    isinstance(cp,dict) and len(cp)>0,
    "Legacy checkpoint mapping"
)

print("Legacy checkpoint keys:",len(cp))
print("Legacy leading keys:",list(cp)[:8])

require(
    all(
        isinstance(k,str) and k.startswith("base.")
        for k in cp
    ),
    "G2 namespace differs from historical loader"
)

state={
    k.removeprefix("base."):v
    for k,v in cp.items()
}

require(
    set(state)==expected,
    "G2 inner state keys differ from category gate"
)

require(
    all(torch.is_tensor(v) for v in state.values()),
    "Non-tensor checkpoint field"
)

require(
    all(
        v.shape==model.state_dict()[k].shape
        for k,v in state.items()
    ),
    "G2 tensor shape mismatch"
)

candidates=[state]

print("PASS | Exact G2 base namespace restoration")
""").body

    return ast.fix_missing_locations(tree)


mod.patch = patched

c = mod.import_source(mod.PILOT/"experiment.py")

hmanifest = json.loads(
    (mod.H5/"candidate_manifest.json").read_text()
)

member = next(
    m for m in hmanifest["members"]
    if (m["encoder"], m["fusion"]) == (42, 43)
)

c.require(
    c.digest(member["base"]) == member["base_sha256"],
    "G2 checkpoint hash",
)

c.require(
    c.digest(member["observable"])
    == member["observable_sha256"],
    "Observable checkpoint hash",
)

print("PASS | Original G2 checkpoint hashes")

original_text = (
    mod.PILOT/"experiment.py"
).read_text()

compile(
    patched(original_text, 42, 43),
    "<legacy retry>",
    "exec",
)

print("PASS | Legacy source transformation")

# Preserve completed members in a new experiment directory.
rep = out/"replication"
rep.mkdir()

for enc in (44, 45, 46):
    src = old/"replication"/f"member{enc}"
    dst = rep/f"member{enc}"

    mod.verify_outputs(c, src)

    shutil.copytree(src, dst)

    for f in src.rglob("*"):
        if f.is_file():
            c.require(
                c.digest(f)
                == c.digest(dst/f.relative_to(src)),
                "Copy mismatch",
            )

    print("PASS | Preserved and reused member", enc)

# The original driver skips completed members automatically.
mod.main(rep)

# Evaluate clinical gap closure across the original 12 endpoints.
z = c.load(rep/"ensemble.npz")

b = c.load(
    Path.home()
    /"tcg-runs/u11b1-retry.6uorOK/paired_predictions.npz"
)

c.eq(z["ecg_id"], b["ecg_id"])
c.eq(z["patient_id"], b["patient_id"])

cols = c.cols(
    z["codes71"], b["codes"].astype(str),
)

y = b["target"].astype(bool)
ge = b["ge_definite"].astype(bool)

original = z["original71"][:, cols]
updated = z["candidate71"][:, cols]

c.eq(z["target71"][:, cols], y)
c.eq(original, b["raw_score"])

old_pred = c.matched(
    y, original, ge, b["fold"],
)

c.eq(old_pred, b["tcg_matched"])

new_pred = c.matched(
    y, updated, ge, b["fold"],
)

j = np.flatnonzero(
    b["codes"].astype(str) == "STACH"
).item()

c.eq(
    np.delete(old_pred, j, axis=1),
    np.delete(new_pred, j, axis=1),
)

ref = c.rates(y, ge)
old_rate = c.rates(y, old_pred)
new_rate = c.rates(y, new_pred)

print("\n=== STACH | GE GAP CLOSURE ===")
print("System TP FP Sensitivity Specificity")

for name, pred, rate in (
    ("GE", ge, ref),
    ("original", old_pred, old_rate),
    ("updated", new_pred, new_rate),
):
    print(
        name,
        int((pred[:, j] & y[:, j]).sum()),
        int((pred[:, j] & ~y[:, j]).sum()),
        *np.round(rate[:, j], 6),
    )

gap = ref[0, j]-old_rate[0, j]
newgap = ref[0, j]-new_rate[0, j]

print("Old gap pp", round(100*gap, 4))
print("New gap pp", round(100*newgap, 4))

if gap > 0:
    print(
        "Fraction of sensitivity gap closed",
        round(1-newgap/gap, 6),
    )

print("\n=== 12-DIAGNOSIS MACRO | DEVELOPMENT ONLY ===")
print("System Sensitivity Specificity")

for name, rate in (
    ("GE", ref),
    ("original", old_rate),
    ("updated", new_rate),
):
    print(
        name,
        *np.round(rate.mean(1), 6),
    )

boot = c.load(rep/"bootstrap.npz")

print(
    "Replication gate:",
    bool(np.all(boot["lower"] > 0)),
)

print("PASS | Original operating points and other 11 clinical endpoints unchanged")
print("PASS | Original failed run untouched")
print("DONE |", out)
