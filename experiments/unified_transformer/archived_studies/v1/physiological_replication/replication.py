import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path.home() / "tcg"
RUNS = Path.home() / "tcg-runs"
OUT = Path(sys.argv[1])

PILOT = RUNS / "u13b.eVyVAT"
SOURCE = PILOT / "experiment.py"

H5 = RUNS / "r2c3h5.bHWvfx/candidate_manifest.json"
CANDIDATE = RUNS / "u12c.BGbalJ/ensemble.npz"

SEEDS = [42, 44, 45, 46]

REFERENCES = {
    42: RUNS / "r2c3h.f1OjRX/scores.npz",
    44: RUNS / "r2c3h34.QNcXZ6/H4_44_predictions.npz",
    45: RUNS / "r2c3h5.bHWvfx/H4_45_predictions.npz",
    46: RUNS / "r2c3h5.bHWvfx/H4_46_predictions.npz"
}

ANCHORS = {
    42: {
        "AFIB": (.98320, .76450),
        "PAC": (.92500, .15928),
        "1AVB": (.94095, .47016),
        "LAO/LAE": (.82605, .08784)
    },
    44: {
        "AFIB": (.98354, .80256),
        "PAC": (.94287, .24666),
        "1AVB": (.93974, .38518),
        "LAO/LAE": (.81232, .11178)
    },
    45: {
        "AFIB": (.98450, .80472),
        "PAC": (.93562, .24539),
        "1AVB": (.93559, .39489),
        "LAO/LAE": (.80285, .07588)
    },
    46: {
        "AFIB": (.98633, .83224),
        "PAC": (.93726, .19751),
        "1AVB": (.93269, .35750),
        "LAO/LAE": (.81952, .09178)
    }
}

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def assignment(nodes, name):
    hits = [
        n for n in nodes
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == name
            for t in n.targets
        )
    ]

    require(len(hits) == 1, f"Nonunique assignment: {name}")

    return hits[0]

def replay_source(seed):
    candidates = [
        RUNS / f"u11c2r.2hi92b/replication/member{seed}/experiment.py",
        RUNS / f"u12c.BGbalJ/member{seed}/experiment.py"
    ]

    for p in candidates:
        if (
            p.is_file()
            and "Frozen H5 member replay, all 71 outputs" in p.read_text()
        ):
            return p

    raise RuntimeError(
        f"No verified replay source for member {seed}: {candidates}"
    )

def prepare_replica(seed, folder):
    source = replay_source(seed)
    fusion = 43 if seed == 42 else seed

    tree = ast.parse(SOURCE.read_text())

    for key, path in [
        ("SOURCE", source),
        ("H4", REFERENCES[seed])
    ]:
        assignment(tree.body, key).value = ast.parse(
            f"Path({str(path)!r})", mode="eval"
        ).body

    main = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )

    replay = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "load_replay"
    )

    assignment(ast.walk(replay), "anchors").value = ast.parse(
        repr(ANCHORS[seed]), mode="eval"
    ).body

    original_pair = ast.dump(ast.parse("(43,43)", mode="eval").body)

    pairs = [
        n for n in ast.walk(main)
        if isinstance(n, ast.Tuple)
        and ast.dump(n) == original_pair
    ]

    require(len(pairs) == 1, "Member identity interface changed")

    pairs[0].elts = [ast.Constant(seed), ast.Constant(fusion)]

    for name, value in [
        ("encoder_seed", seed),
        ("fusion_seed", fusion)
    ]:
        hits = [
            n for n in ast.walk(main)
            if isinstance(n, ast.keyword) and n.arg == name
        ]

        require(len(hits) == 1, f"Metadata interface: {name}")
        hits[0].value = ast.Constant(value)

    hits = [
        n for n in ast.walk(replay)
        if isinstance(n, ast.Constant)
        and n.value == "PASS | Independent member-43 replay:"
    ]

    require(len(hits) == 1, "Replay reporting interface")

    hits[0].value = f"PASS | Independent member-{seed} replay:"

    # Preserve training exactly; consolidate resampling across members.
    start = main.body.index(assignment(main.body, "plans"))

    end = next(
        i for i, n in enumerate(main.body)
        if isinstance(n, ast.Expr)
        and any(
            isinstance(c, ast.Constant)
            and isinstance(c.value, str)
            and "MEAN ABSOLUTE SIGNED TERMS" in c.value
            for c in ast.walk(n)
        )
    )

    require(start < end, "Bootstrap boundary mismatch")

    main.body[start:end] = ast.parse(
        'draws = []\n'
        'contrasts = pd.DataFrame(columns=['
        '"contrast","metric","difference","lower","upper"])\n'
        'print("PASS | Member bootstrap deferred to ensemble")'
    ).body

    script = ast.unparse(ast.fix_missing_locations(tree)) + "\n"

    compile(script, str(folder / "experiment.py"), "exec")

    folder.mkdir(exist_ok=False)

    path = folder / "experiment.py"
    path.write_text(script)

    print("PASS | Prepared", seed, fusion)
    print("Replay source:", source)

    return path

pilot_manifest = json.loads((PILOT / "manifest.json").read_text())

require(pilot_manifest["status"] == "completed", "Incomplete U13-B")

for name in ("experiment.py", "development.npz", "statement_metrics.csv"):
    require(
        digest(PILOT / name) == pilot_manifest["outputs"][name],
        f"Pilot output changed: {name}"
    )

h5 = json.loads(H5.read_text())

inputs = [
    SOURCE,
    PILOT / "development.npz",
    PILOT / "manifest.json",
    H5, CANDIDATE
]

for seed in SEEDS:
    ref = REFERENCES[seed]

    require(
        digest(ref) == h5["score_input_hashes"][str(ref)],
        f"Reference hash mismatch: {seed}"
    )

    inputs.extend([ref, replay_source(seed)])

before = {str(p): digest(p) for p in inputs}

print("PASS | Original pilot and replication input hashes")

scripts = {
    seed: prepare_replica(seed, OUT / f"member{seed}")
    for seed in SEEDS
}

print("PASS | All replica sources compiled")

for seed in SEEDS:
    print("\n=== REPLICATION MEMBER", seed, "===", flush=True)

    script = scripts[seed]

    subprocess.run(
        [sys.executable, "-B", "-u", str(script), str(script.parent)],
        cwd=ROOT,
        check=True
    )

# Reuse the exact pilot weighted metric implementation.
tree = ast.parse(SOURCE.read_text())

metric_function = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "metric_plan"
)

namespace = {"np": np}

exec(
    compile(
        ast.fix_missing_locations(
            ast.Module(body=[metric_function], type_ignores=[])
        ),
        str(SOURCE),
        "exec"
    ),
    namespace
)

metric_plan = namespace["metric_plan"]

members = {}

for seed in [43] + SEEDS:
    folder = PILOT if seed == 43 else OUT / f"member{seed}"

    receipt = json.loads((folder / "manifest.json").read_text())

    require(receipt["status"] == "completed", f"Incomplete member {seed}")

    p = folder / "development.npz"

    require(
        digest(p) == receipt["outputs"][p.name],
        f"Prediction hash: {seed}"
    )

    with np.load(p, allow_pickle=False) as z:
        members[seed] = {
            key: np.array(z[key], copy=True)
            for key in [
                "ecg_id", "patient_id", "codes",
                "target", "arms", "logits"
            ]
        }

reference = members[43]

for seed, data in members.items():
    for key in ("ecg_id", "patient_id", "codes", "target", "arms"):
        np.testing.assert_array_equal(data[key], reference[key])

    require(data["logits"].shape == (4, 2173, 6), "Prediction dimensions")
    require(np.isfinite(data["logits"]).all(), "Invalid logits")

print("PASS | Five-member recording, patient and statement alignment")

codes = reference["codes"].astype(str)
arms = reference["arms"].astype(str)
y = reference["target"]

np.testing.assert_array_equal(
    arms, ["frozen", "real", "permuted", "qrs_only"]
)

np.testing.assert_array_equal(
    codes, ["LVH", "VCLVH", "INVT", "LOWT", "LAO/LAE", "LVOLT"]
)

def ensemble(seeds):
    return np.mean(
        np.stack([
            expit(members[s]["logits"].astype(np.float64))
            for s in seeds
        ]),
        axis=0
    )

nonpilot = ensemble(SEEDS)
five = ensemble([42, 43, 44, 45, 46])

with np.load(CANDIDATE, allow_pickle=False) as z:
    np.testing.assert_array_equal(z["ecg_id"], reference["ecg_id"])
    np.testing.assert_array_equal(z["patient_id"], reference["patient_id"])

    native_codes = z["codes71"].astype(str)

    ix = [list(native_codes).index(c) for c in codes]

    np.testing.assert_array_equal(z["target71"][:, ix], y)

    np.testing.assert_allclose(
        five[0], z["original71"][:, ix],
        rtol=2e-6, atol=2e-6
    )

    np.testing.assert_array_equal(
        z["original71"][:, ix], z["candidate71"][:, ix]
    )

print("PASS | Exact original H5 ensemble reproduced within tolerance")
print("PASS | No AFIB, STACH or candidate modifications")

rows = []

for label, scores in [
    ("replication4", nonpilot),
    ("candidate5_descriptive", five)
]:
    for i, arm in enumerate(arms):
        for j, code in enumerate(codes):
            auc, ap = metric_plan(y[:, j], scores[i, :, j])(
                np.ones(len(y))
            )

            rows.append(dict(
                ensemble=label,
                arm=arm,
                code=code,
                AUROC=auc,
                AP=ap
            ))

metrics = pd.DataFrame(rows)

print("\n=== U13-C | NATIVE STATEMENT RESULTS ===")
print(metrics.round(6).to_string(index=False))

# Primary inference excludes the original pilot member.
plans = [
    [
        metric_plan(y[:, j], nonpilot[i, :, j])
        for j in range(4)
    ]
    for i in range(4)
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

point = contrast(np.ones(len(y)))

_, inv = np.unique(
    reference["patient_id"], return_inverse=True
)

n = inv.max()+1
rng = np.random.default_rng(20270114)
draws = []

for b in range(5000):
    weights = np.bincount(
        rng.integers(n, size=n), minlength=n
    )[inv]

    value = contrast(weights)

    if np.isfinite(value).all():
        draws.append(value)

    if (b+1) % 1000 == 0:
        print("Bootstrap", b+1, "/5000", flush=True)

require(len(draws) >= 4950, "Insufficient valid draws")

draws = np.asarray(draws)

se = draws.std(0, ddof=1)

critical = np.quantile(
    np.max(
        np.abs((draws-point)/np.where(se > 0, se, 1.)),
        axis=1
    ),
    .95
)

lower = point-critical*se
upper = point+critical*se

labels = [
    "primary real-frozen",
    "primary real-permuted",
    "primary real-qrs_only",
    "T-wave real-qrs_only"
]

paired = pd.DataFrame([
    dict(
        contrast=label,
        metric=metric,
        difference=point[k],
        adjusted_lower=lower[k],
        adjusted_upper=upper[k]
    )
    for k, (label, metric) in enumerate(
        (l, m) for l in labels for m in ("AUROC", "AP")
    )
])

print("\n=== FOUR NON-PILOT MEMBERS | ADJUSTED CONTRASTS ===")
print(paired.round(6).to_string(index=False))

# Conservative screening gate; not automatic candidate promotion.
gate = bool(lower[1] > 0 and lower[3] > 0)

print("\nPrimary AP replication gate:", gate)
print("Candidate promotion: deferred")

metrics.to_csv(OUT / "statement_metrics.csv", index=False)
paired.to_csv(OUT / "paired.csv", index=False)

np.savez_compressed(
    OUT / "ensemble.npz",
    ecg_id=reference["ecg_id"],
    patient_id=reference["patient_id"],
    codes=codes,
    target=y,
    arms=arms,
    replication4=nonpilot,
    candidate5=five,
    gate=gate
)

require(
    all(digest(p) == before[str(p)] for p in inputs),
    "Existing inputs modified"
)

(OUT / "manifest.json").write_text(json.dumps(dict(
    status="completed",
    primary_members=SEEDS,
    pilot_member=43,
    replication_gate=gate,
    inputs=before,
    outputs={
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.is_file() and p.name != "run.log"
    },
    bootstrap_draws=len(draws),
    candidate_promoted=False
), indent=2)+"\n")

print("PASS | All five encoder members accounted for")
print("PASS | Original candidate unchanged")
print("PASS | No fold-9/10 evaluation")
print("DONE |", OUT)
