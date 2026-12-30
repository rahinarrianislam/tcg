import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit

ROOT = Path.home() / "tcg"
RUNS = Path.home() / "tcg-runs"
OUT = Path(sys.argv[1])

PILOT = RUNS / "u13b.eVyVAT"
REPLICATION = RUNS / "u13c.61ujow"
EVIDENCE = ROOT / "results/unified_transformer/physiological_evidence_v1"

CODES = ["LVH", "VCLVH", "INVT", "LOWT", "LAO/LAE", "LVOLT"]
GROUPS = ["QRS", "P", "T"]
SEEDS = [42, 44, 45, 46, 43]
ARMS = ["frozen", "real", "permuted", "qrs_only"]

torch.set_num_threads(2)

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

inputs = {}

def verified(folder, name):
    manifest = folder / "manifest.json"
    receipt = json.loads(manifest.read_text())

    require(receipt["status"] == "completed", f"Incomplete: {folder}")

    p = folder / name
    actual = digest(p)

    require(
        receipt["outputs"][name] == actual,
        f"Hash mismatch: {p}"
    )

    inputs[str(p)] = actual
    inputs[str(manifest)] = digest(manifest)

    return p

# Restore only the verified architecture and metric implementation.
source = verified(PILOT, "experiment.py")
tree = ast.parse(source.read_text())

nodes = [
    n for n in tree.body
    if (
        isinstance(n, ast.ClassDef) and n.name == "Head"
    ) or (
        isinstance(n, ast.FunctionDef) and n.name == "metric_plan"
    )
]

require(len(nodes) == 2, "Pilot implementation interface")

namespace = dict(torch=torch, nn=nn, np=np, CODES=CODES)

exec(
    compile(
        ast.fix_missing_locations(
            ast.Module(body=nodes, type_ignores=[])
        ),
        str(source),
        "exec"
    ),
    namespace
)

Head = namespace["Head"]
metric_plan = namespace["metric_plan"]

def shapley(v):
    require(v.shape[0] == 8, "Eight coalitions required")

    out = np.zeros(v.shape[1:] + (3,), dtype=float)

    for j in range(3):
        bit = 1 << j

        for s in range(8):
            if s & bit:
                continue

            k = s.bit_count()
            weight = math.factorial(k) * math.factorial(2-k) / 6

            out[..., j] += weight * (v[s | bit] - v[s])

    np.testing.assert_allclose(
        out.sum(-1), v[7]-v[0],
        atol=1e-9, rtol=1e-9
    )

    return out

def tests():
    rng = np.random.default_rng(7)

    a = rng.normal(size=(10, 6, 3))
    b = rng.normal(size=(10, 6))

    v = np.stack([
        b + sum(
            (a[..., j] for j in range(3) if s & (1 << j)),
            start=np.zeros_like(b)
        )
        for s in range(8)
    ])

    np.testing.assert_allclose(shapley(v), a, atol=1e-12)

    v = np.zeros((8, 1, 1))
    v[7] = 6

    np.testing.assert_allclose(shapley(v), 2.)

    for _ in range(50):
        shapley(rng.normal(size=(8, 10, 6)))

    print("PASS | Additive, interaction and random-coalition Shapley tests")

tests()

with np.load(
    verified(EVIDENCE, "physiological_features.npz"),
    allow_pickle=False
) as z:
    ids = z["ecg_id"]
    patient = z["patient_id"]
    fold = z["fold"]

    x = z["normalized"].astype(np.float32)
    physical = z["physical"]
    center = z["center"]
    scale = z["scale"]
    observed = z["observed"].astype(bool)

require(x.shape == (17412, 12, 3), "Feature shape")
require(observed.all(), "Unexpected missing measurements")
require(set(fold) == set(range(1, 9)), "Fold leakage")

train = np.flatnonzero(fold <= 7)
dev = np.flatnonzero(fold == 8)

require((len(train), len(dev)) == (15239, 2173), "Cohort sizes")
require(not np.intersect1d(patient[train], patient[dev]).size, "Patient leakage")

np.testing.assert_allclose(
    np.arcsinh((physical-center)/scale),
    x, atol=2e-6, rtol=2e-6
)

n = len(dev)

with np.load(
    verified(REPLICATION, "ensemble.npz"),
    allow_pickle=False
) as z:
    np.testing.assert_array_equal(z["ecg_id"], ids[dev])
    np.testing.assert_array_equal(z["patient_id"], patient[dev])
    np.testing.assert_array_equal(z["codes"], CODES)
    np.testing.assert_array_equal(z["arms"], ARMS)

    y = z["target"]
    ensemble4 = z["replication4"]
    ensemble5 = z["candidate5"]

    require(not bool(z["gate"].item()), "Unexpected promotion gate")

print("PASS | Original candidate, cohorts and normalization")

# U13-D1: prespecified exploratory statement-level contrasts.
plans = [
    [
        metric_plan(y[:, j], ensemble4[i, :, j])
        for j in range(6)
    ]
    for i in range(4)
]

PAIRS = [(1, 0), (1, 2), (1, 3), (3, 0)]

def diagnostic_contrast(w):
    values = np.array([
        [p(w) for p in arm] for arm in plans
    ])

    return np.stack([
        values[a]-values[b] for a, b in PAIRS
    ]).reshape(-1)

# Four independent, training-only donor draws per recording.
rng = np.random.default_rng(20270115)

donors = rng.choice(
    train, size=(4, n), replace=True
)

require(
    np.all(patient[donors] != patient[dev][None, :]),
    "Same-patient reference"
)

references = [
    np.zeros((1, n, 12, 3), dtype=np.float32),
    x[donors]
]

M = observed[dev]
X = x[dev]

def predict(head, values, mask):
    with torch.no_grad():
        shift, terms = head(
            torch.from_numpy(
                np.ascontiguousarray(values, dtype=np.float32)
            ),
            torch.from_numpy(
                np.ascontiguousarray(mask, dtype=bool)
            )
        )

    return (
        shift.numpy().astype(float),
        terms.numpy().astype(float)
    )

def restore(folder, arm):
    head = Head(len(CODES))

    head.load_state_dict(
        torch.load(
            verified(folder, arm+".pt"),
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    return head.eval()

# Member × reference × coalition × recording × statement.
coalition_logits = np.empty((5, 2, 8, n, 6))
coalition_prob = np.empty_like(coalition_logits)

signed = np.empty((5, n, 6, 3))

# Member × model arm × group × dose × recording × statement.
gains = np.empty((5, 2, 3, 2, n, 6))

qrs_mask = M.copy()
qrs_mask[:, :, 1:] = False

qrs_x = X.copy()
qrs_x[:, :, 1:] = 0.

for i, seed in enumerate(SEEDS):
    folder = PILOT if seed == 43 else REPLICATION / f"member{seed}"

    with np.load(
        verified(folder, "development.npz"),
        allow_pickle=False
    ) as z:
        for key, expected in [
            ("ecg_id", ids[dev]),
            ("patient_id", patient[dev]),
            ("codes", CODES),
            ("arms", ARMS),
            ("target", y)
        ]:
            np.testing.assert_array_equal(z[key], expected)

        old = z["logits"].astype(float)
        old_terms = z["real_terms"]

    base = old[0]

    real = restore(folder, "real")
    qrs = restore(folder, "qrs_only")

    real_shift, terms = predict(real, X, M)
    qrs_shift, _ = predict(qrs, qrs_x, qrs_mask)

    np.testing.assert_allclose(
        base + real_shift, old[1], atol=2e-6, rtol=2e-6
    )

    np.testing.assert_allclose(
        base + qrs_shift, old[3], atol=2e-6, rtol=2e-6
    )

    np.testing.assert_allclose(
        terms, old_terms, atol=2e-6, rtol=2e-6
    )

    signed[i] = terms.sum(2)

    # U13-D2: exact three-waveform-group coalitions.
    for r, bank in enumerate(references):
        for s in range(8):
            l = np.zeros((n, 6))
            p = np.zeros_like(l)

            for ref in bank:
                mixed = ref.copy()

                for j in range(3):
                    if s & (1 << j):
                        mixed[:, :, j] = X[:, :, j]

                shift, _ = predict(real, mixed, M)
                score = base + shift

                l += score / len(bank)
                p += expit(score) / len(bank)

            coalition_logits[i, r, s] = l
            coalition_prob[i, r, s] = p

        np.testing.assert_allclose(
            coalition_logits[i, r, 7],
            old[1], atol=2e-6, rtol=2e-6
        )

    np.testing.assert_allclose(
        coalition_logits[i, 0, 0],
        base, atol=2e-6, rtol=2e-6
    )

    # U13-D3: measurement-space gain, not waveform refitting.
    for j in range(3):
        for k, factor in enumerate((.8, 1.2)):
            changed = physical[dev].copy()
            changed[:, :, j] *= factor

            z = np.arcsinh(
                (changed-center)/scale
            ).astype(np.float32)

            effect, _ = predict(real, z, M)

            qz = z.copy()
            qz[:, :, 1:] = 0.

            effect_qrs, _ = predict(qrs, qz, qrs_mask)

            gains[i, 0, j, k] = effect-real_shift
            gains[i, 1, j, k] = effect_qrs-qrs_shift

    require(
        np.max(np.abs(gains[i, 1, 1:])) < 1e-7,
        "QRS-only isolation failure"
    )

    print(
        "PASS | Member", seed,
        "checkpoint replay, eight coalitions and gain responses",
        flush=True
    )

np.testing.assert_allclose(
    coalition_prob[:4, 0, 7].mean(0),
    ensemble4[1], atol=2e-6, rtol=2e-6
)

np.testing.assert_allclose(
    coalition_prob[:, 0, 7].mean(0),
    ensemble5[1], atol=2e-6, rtol=2e-6
)

print("PASS | Four- and five-member ensemble replay")

# Primary analysis uses the four non-pilot members.
L = coalition_logits[:4].mean(0)
P = coalition_prob[:4].mean(0)

phi_l = np.stack([shapley(v) for v in L])
phi_p = np.stack([shapley(v) for v in P])

term = signed[:4].mean(0)

np.testing.assert_allclose(
    term.sum(-1), L[0, 7]-L[0, 0],
    atol=2e-6, rtol=2e-6
)

deletion = np.stack([
    L[0, 7]-L[0, 7 ^ (1 << j)]
    for j in range(3)
], axis=-1)

member_phi = np.stack([
    shapley(coalition_logits[i, 0])
    for i in range(4)
])

def positive_weights(j):
    keep = y[:, j] == 1
    w = np.zeros(n)

    _, inv, counts = np.unique(
        patient[dev][keep],
        return_inverse=True, return_counts=True
    )

    w[keep] = 1. / counts[inv]

    return w

def weighted(values, w):
    return np.average(values, axis=0, weights=w)

def top(values):
    return np.abs(values).argmax(-1)

fidelity = []
attributions = []

for j, code in enumerate(CODES):
    w = positive_weights(j)

    pairs = []

    for a in range(4):
        for b in range(a+1, 4):
            pairs.append(weighted(
                top(member_phi[a, :, j]) ==
                top(member_phi[b, :, j]), w
            ))

    mismatch = weighted(
        np.abs(term[:, j]-phi_l[0, :, j]).sum(-1), w
    )

    denominator = weighted(
        np.abs(phi_l[0, :, j]).sum(-1), w
    )

    fidelity.append(dict(
        code=code,
        terms_vs_shapley=weighted(
            top(term[:, j]) == top(phi_l[0, :, j]), w
        ),
        deletion_vs_shapley=weighted(
            top(deletion[:, j]) == top(phi_l[0, :, j]), w
        ),
        cross_reference_agreement=weighted(
            top(phi_p[0, :, j]) == top(phi_p[1, :, j]), w
        ),
        between_member_agreement=float(np.mean(pairs)),
        relative_signed_mismatch=mismatch/max(denominator, 1e-12)
    ))

    for r, ref in enumerate(["zero", "training_donors"]):
        for g, group in enumerate(GROUPS):
            attributions.append(dict(
                code=code,
                reference=ref,
                group=group,
                mean_abs_logit_shapley=weighted(
                    np.abs(phi_l[r, :, j, g]), w
                ),
                mean_signed_logit_shapley=weighted(
                    phi_l[r, :, j, g], w
                ),
                mean_signed_probability_shapley=weighted(
                    phi_p[r, :, j, g], w
                )
            ))

fidelity = pd.DataFrame(fidelity)
attributions = pd.DataFrame(attributions)

print("\n=== U13-D2 | EXACT GROUP EXPLANATION FIDELITY ===")
print(fidelity.round(6).to_string(index=False))

print("\n=== U13-D2 | PHYSIOLOGICAL ATTRIBUTIONS ===")
print(attributions.round(6).to_string(index=False))

# Positive values indicate the intended directional response.
# These are model consistency probes, not clinical causal tests.
checks = [
    ("LVH",   0,  1, 0),
    ("VCLVH", 0,  1, 0),
    ("LVOLT", 0, -1, 0),
    ("LOWT",  2, -1, 0),
    ("LVH",   0,  1, 1),
    ("VCLVH", 0,  1, 1),
    ("LVOLT", 0, -1, 1)
]

G = gains[:4].mean(0)

gain_values = []
gain_weights = []
gain_labels = []

for code, group, direction, arm in checks:
    j = CODES.index(code)

    effect = direction * (
        G[arm, group, 1, :, j] -
        G[arm, group, 0, :, j]
    )

    gain_values.append(effect)
    gain_weights.append(positive_weights(j))

    gain_labels.append(dict(
        code=code,
        arm=["real", "qrs_only"][arm],
        group=GROUPS[group],
        expected_high_minus_low_sign=direction
    ))

gain_values = np.stack(gain_values, axis=1)
gain_weights = np.stack(gain_weights, axis=1)

def gain_contrast(w):
    weights = w[:, None] * gain_weights

    return np.divide(
        (weights*gain_values).sum(0),
        weights.sum(0),
        out=np.full(len(checks), np.nan),
        where=weights.sum(0)>0
    )

# Shared patient-cluster resampling, separate statistical families.
point_d = diagnostic_contrast(np.ones(n))
point_g = gain_contrast(np.ones(n))

_, inv = np.unique(patient[dev], return_inverse=True)
subjects = inv.max()+1

rng = np.random.default_rng(20270116)
draws_d, draws_g = [], []

for b in range(5000):
    w = np.bincount(
        rng.integers(subjects, size=subjects),
        minlength=subjects
    )[inv]

    d = diagnostic_contrast(w)
    g = gain_contrast(w)

    if np.isfinite(d).all() and np.isfinite(g).all():
        draws_d.append(d)
        draws_g.append(g)

    if (b+1) % 1000 == 0:
        print("Bootstrap", b+1, "/5000", flush=True)

require(len(draws_d) >= 4950, "Insufficient bootstrap draws")

def simultaneous(point, draws):
    draws = np.asarray(draws)
    se = draws.std(0, ddof=1)

    critical = np.quantile(
        np.max(
            np.abs((draws-point)/np.where(se > 0, se, 1.)),
            axis=1
        ),
        .95
    )

    return point-critical*se, point+critical*se

lo_d, hi_d = simultaneous(point_d, draws_d)
lo_g, hi_g = simultaneous(point_g, draws_g)

rows = []

for k, (pair, code, metric) in enumerate(
    (p, c, m)
    for p in PAIRS
    for c in CODES
    for m in ("AUROC", "AP")
):
    rows.append(dict(
        contrast=f"{ARMS[pair[0]]}-{ARMS[pair[1]]}",
        code=code,
        metric=metric,
        difference=point_d[k],
        adjusted_lower=lo_d[k],
        adjusted_upper=hi_d[k]
    ))

diagnostic = pd.DataFrame(rows)

gain_results = pd.DataFrame([
    dict(
        **label,
        directional_effect=point_g[k],
        adjusted_lower=lo_g[k],
        adjusted_upper=hi_g[k],
        fraction_directionally_consistent=weighted(
            gain_values[:, k] > 0,
            gain_weights[:, k]
        )
    )
    for k, label in enumerate(gain_labels)
])

print("\n=== U13-D1 | EXPLORATORY DIAGNOSIS-SPECIFIC CONTRASTS ===")
print(diagnostic.round(6).to_string(index=False))

print("\n=== U13-D3 | PHYSIOLOGICAL GAIN CONSISTENCY ===")
print(gain_results.round(6).to_string(index=False))

diagnostic.to_csv(OUT/"diagnostic_contrasts.csv", index=False)
fidelity.to_csv(OUT/"explanation_fidelity.csv", index=False)
attributions.to_csv(OUT/"group_shapley.csv", index=False)
gain_results.to_csv(OUT/"gain_consistency.csv", index=False)

np.savez_compressed(
    OUT/"explanation_audit.npz",
    ecg_id=ids[dev],
    patient_id=patient[dev],
    codes=np.array(CODES),
    groups=np.array(GROUPS),
    member_seeds=np.array(SEEDS),
    target=y,
    donor_ecg_id=ids[donors],
    coalition_logits=coalition_logits,
    coalition_probabilities=coalition_prob,
    logit_shapley=phi_l,
    probability_shapley=phi_p,
    signed_terms=term,
    deletion=deletion,
    gain_responses=gains
)

require(
    all(digest(Path(p)) == h for p, h in inputs.items()),
    "Frozen input modified"
)

(OUT/"manifest.json").write_text(json.dumps(dict(
    status="completed",
    inputs=inputs,
    outputs={
        p.name: digest(p)
        for p in OUT.iterdir()
        if p.is_file() and p.name != "run.log"
    },
    nonpilot_members=SEEDS[:4],
    diagnosis_contrasts=len(diagnostic),
    gain_contrasts=len(gain_results),
    bootstrap_draws=len(draws_d),
    candidate_promoted=False,
    intervention_scope="frozen residual measurement branch only"
), indent=2)+"\n")

print("\nPASS | 48 adjusted diagnostic contrasts")
print("PASS | Exact eight-coalition Shapley additivity")
print("PASS | Both reference definitions")
print("PASS | QRS-only intervention isolation")
print("PASS | No checkpoint or candidate modifications")
print("PASS | No fold-9/10 access")
print("DONE |",OUT)
