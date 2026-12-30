"""Construct native PTB-XL targets independently of tensor availability."""

import argparse
import ast
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ptb-xl/1.0.3"

DB = DATA / "ptbxl_database.csv"
TAX = DATA / "scp_statements.csv"

CACHE = ROOT / (
    "results/ac15_hierarchical_v1/"
    "514dfbf2741ce8cd41a8/beat_features.npz"
)

TENSORS = ROOT / "results/hyp_twelve_lead_v1/tensors"
PROTOCOL = ROOT / "experiments/representation/protocols/U8A.md"

CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer_ids(values):
    a = np.asarray(values, dtype=np.float64)

    require(
        np.isfinite(a).all()
        and np.equal(a, np.floor(a)).all(),
        "Non-integral identifier or fold",
    )

    return a.astype(np.int64)


def vocabulary(path):
    v = pd.read_csv(
        path, index_col=0, keep_default_na=False
    )

    v.index = v.index.astype(str)

    require(
        len(v) == 71 and v.index.is_unique,
        "Unexpected taxonomy",
    )

    v = (
        v.sort_index()
        .rename_axis("code")
        .reset_index()
    )

    categories = ["diagnostic", "form", "rhythm"]

    for col in categories:
        z = pd.to_numeric(
            v[col].replace("", "0"),
            errors="raise",
        )

        require(
            z.isin([0, 1]).all(),
            f"Invalid {col} membership",
        )

        v[col] = z.astype(bool)

    require(
        v[categories].sum().tolist() == [44, 19, 12],
        "Unexpected category counts",
    )

    require(
        int((v.diagnostic & v.form).sum()) == 4,
        "Unexpected category overlap",
    )

    require(
        v[categories].any(axis=1).all(),
        "Uncategorized statement",
    )

    require(
        set(v.loc[v.diagnostic, "diagnostic_class"])
        == set(CLASSES),
        "Unexpected superclass mapping",
    )

    return v


def encode(strings, codes, diagnostic):
    index = {
        code: j for j, code in enumerate(codes)
    }

    present = np.zeros(
        (len(strings), len(codes)), dtype=bool
    )

    likelihood = np.full(
        present.shape, np.nan, dtype=np.float32
    )

    for i, raw in enumerate(strings):
        node = ast.parse(raw, mode="eval").body

        require(
            isinstance(node, ast.Dict),
            f"Invalid annotation at row {i}",
        )

        record = ast.literal_eval(node)

        require(
            len(record) == len(node.keys),
            f"Duplicate code at row {i}",
        )

        for code, value in record.items():
            require(
                code in index,
                f"Unknown SCP code: {code}",
            )

            require(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and np.isfinite(value)
                and 0 <= value <= 100,
                f"Invalid likelihood: {code} {value}",
            )

            j = index[code]

            present[i, j] = True
            likelihood[i, j] = value

    # Annotation presence, not confirmed physiological truth.
    eligible = np.broadcast_to(
        present.any(1)[:, None], present.shape
    ).copy()

    confidence_eligible = eligible & ~(
        present
        & diagnostic[None, :]
        & (likelihood == 0)
    )

    require(
        np.array_equal(
            present, np.isfinite(likelihood)
        ),
        "Presence mismatch",
    )

    return (
        present,
        likelihood,
        eligible,
        confidence_eligible,
    )


def snapshot():
    require(
        TENSORS.is_dir(),
        "Missing historical tensor directory",
    )

    rows = []

    for path in sorted(TENSORS.glob("tcg12_*.npz")):
        match = re.fullmatch(
            r"tcg12_(\d+)\.npz", path.name
        )

        require(
            match is not None,
            f"Unexpected tensor name: {path.name}",
        )

        stat = path.stat()

        require(
            path.is_file() and stat.st_size > 0,
            f"Invalid tensor file: {path}",
        )

        rows.append((
            int(match[1]),
            path.name,
            stat.st_size,
            stat.st_mtime_ns,
        ))

    frame = pd.DataFrame(
        rows,
        columns=[
            "ecg_id", "filename", "bytes", "mtime_ns"
        ],
    )

    require(
        len(frame) > 0 and frame.ecg_id.is_unique,
        "Duplicate or empty tensor inventory",
    )

    return (
        frame.sort_values("ecg_id")
        .reset_index(drop=True)
    )


def smoke():
    p, l, e, c = encode(
        [
            '{"A": 0, "B": 0, "C": 100}',
            '{"A": 15}',
            '{}',
        ],
        ["A", "B", "C"],
        np.array([True, False, True]),
    )

    assert p[0].all()
    assert l[0, 0] == 0
    assert not c[0, 0]
    assert c[0, 1]

    assert p[1, 0]
    assert l[1, 0] == 15
    assert c[1, 0]

    assert not p[1, 1]
    assert np.isnan(l[1, 1])
    assert e[1, 1]

    assert not e[2].any()
    assert not c[2].any()

    for bad in (
        '{"A": 0, "A": 1}',
        '{"UNKNOWN": 50}',
        '{"A": 101}',
    ):
        try:
            encode(
                [bad], ["A"], np.array([True])
            )
        except ValueError:
            continue

        raise AssertionError(
            f"Accepted invalid annotation {bad}"
        )

    print("PASS | Target semantics and invalid-input rejection")


def evaluate(out, inventory):
    smoke()

    v = vocabulary(TAX)
    codes = v.code.to_numpy(dtype=str)
    diagnostic = v.diagnostic.to_numpy()

    meta = pd.read_csv(
        DB,
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
            "filename_hr",
            "scp_codes",
        ],
    ).sort_values("ecg_id").reset_index(drop=True)

    for col in ("ecg_id", "patient_id", "strat_fold"):
        meta[col] = integer_ids(meta[col])

    require(
        len(meta) == 21799 and meta.ecg_id.is_unique,
        "Unexpected release size",
    )

    require(
        meta.patient_id.nunique() == 18869,
        "Unexpected patient count",
    )

    require(
        set(meta.strat_fold) == set(range(1, 11)),
        "Unexpected folds",
    )

    require(
        meta.groupby("patient_id")
        .strat_fold.nunique().max() == 1,
        "Patient crosses folds",
    )

    idx = pd.read_csv(inventory)

    pd.testing.assert_frame_equal(idx, snapshot())

    all_ids = set(meta.ecg_id)
    tensor_ids = set(idx.ecg_id)

    with np.load(CACHE, allow_pickle=False) as z:
        cache_ids = integer_ids(z["ecg_id"])

    require(
        cache_ids.ndim == 1
        and len(np.unique(cache_ids)) == len(cache_ids),
        "Repeated cache ID",
    )

    require(
        set(cache_ids) <= tensor_ids <= all_ids,
        "Inventory alignment failed",
    )

    require(
        meta.loc[
            meta.ecg_id.isin(cache_ids), "strat_fold"
        ].max() <= 9,
        "Unexpected fold-10 cache entry",
    )

    meta["tensor_present"] = meta.ecg_id.isin(tensor_ids)
    meta["old_cache"] = meta.ecg_id.isin(cache_ids)

    keys = [
        "ecg_id",
        "patient_id",
        "strat_fold",
        "filename_hr",
        "tensor_present",
        "old_cache",
    ]

    meta[keys].to_csv(
        out / "cohort.csv", index=False
    )

    recovery = meta.loc[
        (meta.strat_fold <= 9) & ~meta.tensor_present,
        keys,
    ]

    recovery.to_csv(
        out / "recovery_queue.csv", index=False
    )

    coverage = meta.groupby("strat_fold").agg(
        recordings=("ecg_id", "size"),
        patients=("patient_id", "nunique"),
        tensor_present=("tensor_present", "sum"),
        old_cache=("old_cache", "sum"),
    )

    coverage["missing"] = (
        coverage.recordings - coverage.tensor_present
    )

    coverage.to_csv(out / "fold_coverage.csv")

    print("=== FULL COHORT INVENTORY ===")
    print(coverage.to_string())

    # Parse labels from training and development only.
    rows = meta.loc[
        meta.strat_fold <= 8
    ].reset_index(drop=True)

    p, l, e, c = encode(
        rows.scp_codes.tolist(),
        codes,
        diagnostic,
    )

    require(
        p.shape == (17418, 71),
        "Unexpected development target dimensions",
    )

    folds = rows.strat_fold.to_numpy()
    patients = rows.patient_id.to_numpy()

    present_tensor = rows.tensor_present.to_numpy()
    old_cache = rows.old_cache.to_numpy()

    superclass = np.stack([
        p[:, diagnostic & (
            v.diagnostic_class.to_numpy() == cls
        )].any(1)
        for cls in CLASSES
    ], axis=1)

    stats = []

    for name, take in (
        ("train", folds <= 7),
        ("development", folds == 8),
    ):
        np.savez_compressed(
            out / f"{name}_targets.npz",
            ecg_id=rows.ecg_id.to_numpy()[take],
            patient_id=patients[take],
            fold=folds[take],
            codes=codes,
            target=p[take],
            likelihood=l[take],
            eligible=e[take],
            confidence_eligible=c[take],
            superclass_codes=np.asarray(CLASSES),
            superclass_presence=superclass[take],
            tensor_present=present_tensor[take],
            old_cache=old_cache[take],
        )

        for j, code in enumerate(codes):
            pos = take & p[:, j] & e[:, j]
            neg = take & ~p[:, j] & e[:, j]

            stats.append(dict(
                split=name,
                code=code,
                positive=int(pos.sum()),
                negative=int(neg.sum()),
                masked=int(
                    (take & ~e[:, j]).sum()
                ),
                positive_patients=int(
                    len(np.unique(patients[pos]))
                ),
                negative_patients=int(
                    len(np.unique(patients[neg]))
                ),
                present_zero=int(
                    (pos & (l[:, j] == 0)).sum()
                ),
                confidence_masked=int(
                    (take & e[:, j] & ~c[:, j]).sum()
                ),
                tensor_positive=int(
                    (pos & present_tensor).sum()
                ),
                cache_positive=int(
                    (pos & old_cache).sum()
                ),
            ))

    support = pd.DataFrame(stats)

    support["missing_tensor_positive"] = (
        support.positive - support.tensor_positive
    )

    support["missing_cache_positive"] = (
        support.positive - support.cache_positive
    )

    v.to_csv(
        out / "vocabulary.csv", index=False
    )

    support.to_csv(
        out / "support.csv", index=False
    )

    print("=== RHYTHM SUPPORT ===")

    print(
        support[
            support.code.isin(
                v.loc[v.rhythm, "code"]
            )
        ][[
            "split",
            "code",
            "positive",
            "positive_patients",
            "cache_positive",
            "tensor_positive",
            "missing_tensor_positive",
        ]].to_string(index=False)
    )

    print("=== DEVELOPMENT-ONLY LABEL SUPPORT ===")

    print(
        support.groupby("split").agg(
            statements=("code", "size"),
            positive_zero=(
                "positive",
                lambda x: int((x == 0).sum()),
            ),
            fewer_than_20_positive_patients=(
                "positive_patients",
                lambda x: int((x < 20).sum()),
            ),
            zero_likelihood_annotations=(
                "present_zero", "sum"
            ),
        ).to_string()
    )

    require(
        len(support) == 142,
        "Incomplete support table",
    )

    pd.testing.assert_frame_equal(idx, snapshot())

    policy = {
        "primary": "native annotation presence",
        "primary_mask": "nonempty annotation dictionary",
        "sensitivity": (
            "mask documented diagnostic codes "
            "with zero likelihood"
        ),
        "likelihood_missing": "NaN for absent code",
        "superclasses": (
            "diagnostic code presence union, "
            "not historical confidence endpoint"
        ),
        "training_folds": list(range(1, 8)),
        "development_folds": [8],
        "withheld_folds": [9, 10],
        "classes": 71,
        "recovery_count": len(recovery),
    }

    (out / "policy.json").write_text(
        json.dumps(policy, indent=2) + "\n"
    )

    print("PASS | All 71 statements retained")
    print("PASS | Deterministic vocabulary and patient isolation")
    print("PASS | Original tensor inventory unchanged")
    print("PASS | No fold-9/10 label encoding")
    print("PASS | No extraction or model fitting")

    print(f"DONE | {out.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--out", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--self-test", action="store_true")

    args = parser.parse_args()

    if args.self_test:
        smoke()
        return

    if args.out is not None:
        require(
            args.inventory is not None,
            "Missing inventory",
        )

        args.out.mkdir(
            parents=True, exist_ok=False
        )

        evaluate(args.out, args.inventory)
        return

    from reproducibility.provenance import run

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    base = ROOT / "results/u8a_native_targets_v1" / stamp

    base.mkdir(
        parents=True, exist_ok=False
    )

    inventory = base / "tensor_inventory.csv"

    snapshot().to_csv(
        inventory, index=False
    )

    out = base / "targets"

    record = run(
        ROOT,
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "experiments.representation.u8a_native_targets",
            "--out",
            str(out),
            "--inventory",
            str(inventory),
        ],
        inputs=[
            DB,
            TAX,
            CACHE,
            PROTOCOL,
            inventory,
        ],
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u8a",
        seeds=[],
    )

    require(
        record["status"] == "completed",
        record["status"],
    )

    print("RUN:", base.relative_to(ROOT))


if __name__ == "__main__":
    main()
