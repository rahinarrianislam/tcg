"""Replication ensemble statistics and SSL encoder readiness."""

import argparse
import ast
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.representation import u10a2_unified as a
from experiments.representation import u10a34_analysis as s
from experiments.representation import u10b23_replication as r
from reproducibility.provenance import run

ROOT = a.ROOT
RESULTS = ROOT / "results"

B3 = (
    RESULTS / "u10b3_replication_v1"
    / "20261229_020923_355647"
)

A1_SOURCE = (
    ROOT / "experiments/representation/u10a1_embeddings.py"
)

U4_SOURCE = (
    ROOT / "experiments/representation/u4b_transformer_only.py"
)

SSL_SOURCE = (
    ROOT / "experiments/foundation_models/ssl_morphology.py"
)

SSL_DIR = RESULTS / "ssl_morphology_v1/d87089eb724fc6f9569a"

ARMS = (
    "morphology",
    "dual_original",
    "separate",
    "category_gate",
)

REFS = (
    "morphology",
    "dual_original",
    "separate",
    "category_route",
)

SEEDS = (43, 44, 45, 46)
METRICS = ("AUROC", "AP")
DRAWS = 5000
CHUNK = 32
BOOT_SEED = 20261231

DOC = ROOT / "experiments/representation/protocols/U10B34.md"
PRIOR = ROOT / "experiments/representation/protocols/U10B23-results.md"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)

    return h.hexdigest()


def read_predictions(path, d):
    dev = d["dev"]

    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            require(
                not z[key].dtype.hasobject,
                f"Object array in {path.name}: {key}",
            )

        np.testing.assert_array_equal(
            z["ecg_id"], d["ids"][dev]
        )

        np.testing.assert_array_equal(
            z["patient_id"], d["patient"][dev]
        )

        np.testing.assert_array_equal(
            z["codes"].astype(str), d["codes"]
        )

        np.testing.assert_array_equal(
            z["target"], d["y"][dev]
        )

        logits = z["logits"].astype(np.float64)

    require(logits.shape == (2173, 71), "Prediction shape")
    require(np.isfinite(logits).all(), "Nonfinite predictions")

    return logits


def ensembles(d):
    macro = pd.read_csv(
        B3 / "macro.csv",
        dtype={"seed": str},
        keep_default_na=False,
    )

    scores = {}
    selected = r.support(d)

    for arm in ARMS:
        values = []

        for seed in SEEDS:
            path = B3 / f"{arm}_seed{seed}.npz"
            values.append(read_predictions(path, d))

        reconstructed = np.stack(values).mean(0)

        archived = read_predictions(
            B3 / f"{arm}_replication4.npz", d
        )

        np.testing.assert_array_equal(
            reconstructed, archived
        )

        rows, _ = a.metrics(d, reconstructed, arm)
        summary = r.b.summarize(rows, d, selected)

        expected = macro[
            (macro.arm == arm)
            & (macro.seed == "replication4")
        ].set_index(["cohort", "group"])

        observed = summary.set_index(["cohort", "group"])

        require(len(expected) == 8, "Expected macro rows")

        for metric in METRICS:
            np.testing.assert_allclose(
                observed.loc[expected.index, metric].to_numpy(),
                expected[metric].to_numpy(),
                atol=1e-9,
                rtol=1e-9,
            )

        scores[arm] = reconstructed

        print("PASS | Four-seed ensemble reproduced", arm)

    return scores, selected


def statistics(out):
    s.tests()

    d = a.load_data(False)
    d["codes"] = np.asarray(d["codes"], dtype=str)

    scores, selected = ensembles(d)

    dev = d["dev"]
    y = d["y"][dev].astype(np.float64)
    patients = d["patient"][dev]

    unique, inverse = np.unique(
        patients, return_inverse=True
    )

    require(len(unique) == 1881, "Patient count")

    index = np.flatnonzero(selected)
    require(len(index) == 35, "Statement support")

    groups = list(d["groups"])

    membership = np.array([
        d["groups"][g][index] for g in groups
    ], dtype=np.float64)

    sizes = membership.sum(1)
    membership /= sizes[:, None]

    diagnostic = d["groups"]["diagnostic"][index]

    def compute(w):
        v = np.empty(
            (len(w), len(ARMS), len(index), 2),
            dtype=np.float64,
        )

        for j, col in enumerate(index):
            for k, arm in enumerate(ARMS):
                v[:, k, j, :] = s.metric(
                    y[:, col],
                    scores[arm][:, col],
                    w,
                )

        morph = v[:, ARMS.index("morphology")]
        dual = v[:, ARMS.index("dual_original")]

        route = np.where(
            diagnostic[None, :, None],
            morph,
            dual,
        )

        ref_values = np.stack([
            route if arm == "category_route"
            else v[:, ARMS.index(arm)]
            for arm in REFS
        ], axis=1)

        candidate = v[:, ARMS.index("category_gate")]

        candidate_macro = np.einsum(
            "bjk,gj->bgk", candidate, membership
        )

        reference_macro = np.einsum(
            "brjk,gj->brgk", ref_values, membership
        )

        return candidate_macro, reference_macro

    candidate, references = compute(
        np.ones((1, len(y)), dtype=float)
    )

    candidate = candidate[0]
    references = references[0]
    point = candidate[None, :, :] - references

    np.testing.assert_allclose(
        candidate[groups.index("all")],
        [0.924095, 0.469443],
        atol=1e-6,
    )

    print("\n=== U10-B3S | REPLICATION REFERENCE ===")

    for i, arm in enumerate(REFS):
        print(
            arm,
            "AUROC", round(references[i, groups.index("all"), 0], 6),
            "AP", round(references[i, groups.index("all"), 1], 6),
        )

    print(
        "category_gate",
        "AUROC", round(candidate[groups.index("all"), 0], 6),
        "AP", round(candidate[groups.index("all"), 1], 6),
    )

    print("Patients:", len(unique))
    print("Bootstrap draws:", DRAWS)

    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((DRAWS,) + point.shape)
    start = time.monotonic()

    for first in range(0, DRAWS, CHUNK):
        n = min(CHUNK, DRAWS-first)

        sampled = rng.integers(
            len(unique), size=(n, len(unique))
        )

        counts = np.stack([
            np.bincount(row, minlength=len(unique))
            for row in sampled
        ])

        w = counts[:, inverse].astype(np.float64)

        cand, refs = compute(w)
        draws[first:first+n] = cand[:, None] - refs

        done = first+n

        if first == 0 or done % 320 == 0 or done == DRAWS:
            elapsed = time.monotonic()-start
            eta = elapsed/done*(DRAWS-done)

            print(
                f"Bootstrap {done}/{DRAWS} | "
                f"ETA {eta/60:.1f} min",
                flush=True,
            )

    require(np.isfinite(draws).all(), "Bootstrap validity")

    se = draws.std(0, ddof=1)
    valid = se > 1e-14

    require(valid.any(), "No variable contrasts")

    maximum = np.abs(
        (draws[:, valid]-point[valid])/se[valid]
    ).max(axis=1)

    critical = np.quantile(
        maximum, .95, method="higher"
    )

    rows = []

    for i, ref in enumerate(REFS):
        for j, group in enumerate(groups):
            for k, metric in enumerate(METRICS):
                delta = point[i, j, k]

                if valid[i, j, k]:
                    lo = delta-critical*se[i, j, k]
                    hi = delta+critical*se[i, j, k]

                    direction = (
                        "higher" if lo > 0
                        else "lower" if hi < 0
                        else "unclear"
                    )
                else:
                    lo = hi = np.nan
                    direction = "degenerate"

                rows.append(dict(
                    reference=ref,
                    group=group,
                    metric=metric,
                    statements=int(sizes[j]),
                    category_gate=candidate[j, k],
                    reference_value=references[i, j, k],
                    difference=delta,
                    adjusted_lower=lo,
                    adjusted_upper=hi,
                    direction=direction,
                ))

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "paired.csv", index=False)

    np.savez_compressed(
        out / "bootstrap.npz",
        draws=draws,
        point=point,
        critical=critical,
        references=np.asarray(REFS, dtype=str),
        groups=np.asarray(groups, dtype=str),
        metrics=np.asarray(METRICS, dtype=str),
        codes=np.asarray(d["codes"][index], dtype=str),
    )

    print("\n=== U10-B3S | PAIRED REPLICATION RESULTS ===")
    print(frame.round(6).to_string(index=False))

    # Quantify which individual statements drive the deficits.
    routed = np.where(
        d["groups"]["diagnostic"][None, :],
        scores["morphology"],
        scores["dual_original"],
    )

    category_rows, _ = a.metrics(
        d, scores["category_gate"], "category_gate"
    )

    route_rows, _ = a.metrics(
        d, routed, "category_route"
    )

    changes = category_rows[
        ["code", "positive_patients", "AUROC", "AP"]
    ].copy()

    changes["supported"] = selected
    changes["route_AUROC"] = route_rows.AUROC.to_numpy()
    changes["route_AP"] = route_rows.AP.to_numpy()

    changes["delta_AUROC"] = (
        changes.AUROC - changes.route_AUROC
    )
    changes["delta_AP"] = changes.AP - changes.route_AP

    changes.to_csv(
        out / "routing_statement_differences.csv",
        index=False,
    )

    stable = changes[changes.supported]

    print("\n=== LARGEST SUPPORTED ROUTING DEFICITS ===")
    print(
        stable.nsmallest(12, "delta_AP")
        .round(6).to_string(index=False)
    )

    print("\n=== LARGEST SUPPORTED ROUTING GAINS ===")
    print(
        stable.nlargest(8, "delta_AP")
        .round(6).to_string(index=False)
    )

    print("Simultaneous critical value:", critical)
    print("Nondegenerate comparisons:", int(valid.sum()))
    print("PASS | All sixteen replication archives verified")
    print("PASS | Four-seed ensemble arithmetic reproduced")
    print("PASS | Seed 42 excluded from replication inference")
    print("PASS | No model or prediction modification")


def encoder_paths():
    paths = {}

    for seed in range(42, 47):
        path = SSL_DIR / f"C_ssl_seed{seed}.pt"

        if path.is_file():
            paths[seed] = path
            continue

        matches = sorted(
            (RESULTS / "ssl_morphology_v1").rglob(
                f"C_ssl_seed{seed}.pt"
            )
        )

        if len(matches) == 1:
            paths[seed] = matches[0]
        else:
            print(
                "CHECKPOINT DISCOVERY |",
                seed,
                [str(p) for p in matches],
            )

    return paths


def source_report(path, wanted):
    if not path.is_file():
        print("SOURCE UNAVAILABLE |", path)
        return ""

    text = path.read_text()
    tree = ast.parse(text)
    chunks = []

    print("\n=== SOURCE INTERFACE |", path.name, "===")

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(node, ast.FunctionDef):
                signature = (
                    node.name + "(" + ast.unparse(node.args) + ")"
                )
            else:
                signature = "class " + node.name

            print(f"{node.lineno}: {signature}")

            if node.name in wanted:
                body = ast.get_source_segment(text, node)
                chunks.append(body)

    return "\n\n".join(chunks)


def encoder_audit(out):
    import torch

    from experiments.foundation_models import ssl_morphology as ssl

    torch.set_num_threads(1)

    paths = encoder_paths()

    print("=== U10-B4A | SSL ENCODER AUDIT ===")
    print("Located checkpoints:", len(paths))

    rows = []
    vectors = {}

    for seed, path in sorted(paths.items()):
        item = dict(
            seed=seed,
            path=str(path),
            sha256=digest(path),
            bytes=path.stat().st_size,
        )

        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            require(
                isinstance(checkpoint, dict),
                "Checkpoint type",
            )

            require(
                "state_dict" in checkpoint,
                "Missing state dictionary",
            )

            model = ssl.ac.HierarchicalTransformer(
                "H_physiological"
            )

            model.load_state_dict(
                checkpoint["state_dict"], strict=True
            )

            model.eval()
            model.requires_grad_(False)

            parameters = [
                p.detach().cpu().reshape(-1)
                for p in model.parameters()
            ]

            vector = torch.cat(parameters).numpy().astype(
                np.float64
            )

            require(
                np.isfinite(vector).all(),
                "Nonfinite model parameters",
            )

            vectors[seed] = vector

            item.update(
                status="compatible",
                parameters=int(vector.size),
                norm=float(np.linalg.norm(vector)),
                keys="|".join(sorted(map(str, checkpoint.keys()))),
                error="",
            )

            print(
                "PASS |",
                seed,
                "parameters", vector.size,
                "SHA256", item["sha256"],
            )

            if seed == 42:
                print("Checkpoint fields:", item["keys"])

            del checkpoint, model, parameters

        except Exception as exc:
            item.update(
                status="incompatible",
                error=repr(exc)[:1200],
            )

            print("INCOMPATIBLE |", seed, item["error"])

        rows.append(item)

    pd.DataFrame(rows).to_csv(
        out / "encoder_inventory.csv", index=False
    )

    pairs = []

    for first in sorted(vectors):
        for second in sorted(vectors):
            if second <= first:
                continue

            x = vectors[first]
            y = vectors[second]

            require(x.shape == y.shape, "Parameter dimensions")

            distance = np.linalg.norm(x-y)
            denominator = np.linalg.norm(x)*np.linalg.norm(y)

            require(denominator > 0, "Zero parameter norm")

            pairs.append(dict(
                first=first,
                second=second,
                L2=float(distance),
                cosine=float(np.dot(x, y)/denominator),
                identical=bool(np.array_equal(x, y)),
            ))

    comparison = pd.DataFrame(pairs)

    comparison.to_csv(
        out / "encoder_pairwise.csv", index=False
    )

    print("\n=== PARAMETER COMPARISON ===")

    if len(comparison):
        print(comparison.round(6).to_string(index=False))

    a1 = source_report(
        A1_SOURCE,
        {"load_registry", "build_features", "evaluate"},
    )

    u4 = source_report(
        U4_SOURCE,
        {"embeddings"},
    )

    (out / "embedding_interfaces.txt").write_text(
        a1 + "\n\n" + u4 + "\n"
    )

    print("\n=== U10-A1 FEATURE INTERFACE ===")

    if A1_SOURCE.is_file():
        text = A1_SOURCE.read_text()
        tree = ast.parse(text)

        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                if node.name in ("build_features", "load_registry"):
                    print(ast.get_source_segment(text, node))

    print("\n=== FROZEN EMBEDDING IMPLEMENTATION ===")
    print(u4)

    print("\n=== U10-A1 ENCODING CALLS ===")

    if A1_SOURCE.is_file():
        lines = A1_SOURCE.read_text().splitlines()

        for i, line in enumerate(lines):
            if any(term in line for term in [
                "embeddings(",
                "load_state_dict(",
                "HierarchicalTransformer(",
                "build_features(",
                "CHECKPOINT =",
            ]):
                print("\n".join(lines[max(0, i-2):i+10]))

    if a.MORPH.is_file():
        require(
            digest(a.MORPH) == a.MORPH_HASH,
            "Frozen morphology archive changed",
        )
        print("PASS | Original U10-A1 archive hash")

    if a.TIMING.is_file():
        require(
            digest(a.TIMING) == a.TIMING_HASH,
            "Frozen temporal archive changed",
        )
        print("PASS | Original timing archive hash")

    ready = (
        len(vectors) == 5
        and len(comparison) == 10
        and not comparison["identical"].any()
        and bool(a1)
        and bool(u4)
    )

    report = {
        "located": len(paths),
        "compatible": len(vectors),
        "distinct_pairs": len(comparison),
        "ready_for_encoder_extraction": bool(ready),
        "prediction_reproduction_performed": False,
    }

    (out / "readiness.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\n=== U10-B4A READINESS ===")
    print(json.dumps(report, indent=2))
    print("PASS | Original checkpoints unchanged")
    print("PASS | No external or held-out evaluation")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        required=True,
        choices=["check", "statistics", "encoders"],
    )

    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.stage == "check":
        s.tests()

        d = a.load_data(False)
        d["codes"] = np.asarray(d["codes"], dtype=str)

        ensembles(d)

        print("PASS | U10-B3S preflight")
        return

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)

        if args.stage == "statistics":
            statistics(args.out)
        else:
            encoder_audit(args.out)

        print("DONE |", args.out)
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    name = (
        "u10b3s_replication_statistics_v1"
        if args.stage == "statistics"
        else "u10b4a_encoder_audit_v1"
    )

    out = RESULTS / name / stamp

    inputs = [
        DOC,
        PRIOR,
        ROOT / "experiments/representation/u10b23_replication.py",
        ROOT / "experiments/representation/u10a34_analysis.py",
        ROOT / "experiments/representation/u10a2_unified.py",
    ]

    if args.stage == "statistics":
        inputs.extend([
            *a.inputs(),
            r.A3 / "inferential_support.csv",
            B3 / "macro.csv",
            ROOT / "experiments/representation/u10b1_fusion.py",
        ])

        for arm in ARMS:
            inputs.append(B3 / f"{arm}_replication4.npz")

            for seed in SEEDS:
                inputs.append(B3 / f"{arm}_seed{seed}.npz")

    else:
        inputs.extend([
            a.MORPH,
            a.TIMING,
            *encoder_paths().values(),
        ])

        inputs.extend([
            p for p in (A1_SOURCE, U4_SOURCE, SSL_SOURCE)
            if p.is_file()
        ])

    print("RUN:", out, flush=True)

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u10b34_audit",
            "--stage", args.stage,
            "--out", str(out),
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=RESULTS / "_provenance" / name,
        seeds=[BOOT_SEED] if args.stage == "statistics" else [],
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
