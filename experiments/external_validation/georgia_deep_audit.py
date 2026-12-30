"""GEV8-E: audit native DeepECG predictions and preprocessing."""

import argparse
import hashlib
import json
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.commercial_benchmarks import m9_public_clinical as m9
from experiments.external_validation import georgia_subtype_comparison as d
from reproducibility.provenance import run


PTB = Path(
    "results/m9_public_clinical_v1/"
    "20261228_022209/deep_full"
)

GEORGIA = d.FILES["DeepECG_SL"]

WEIGHT = (
    Path.home() / "tcg-external-models/weights/"
    "82274f2e6da2414ab37f209fd9bbb8d480f9543a/"
    "efficientnet_deepecg_unscaled.pt"
)

WEIGHT_SHA = (
    "247fa9b57dfc1f8ea2c968302a8e88cf6"
    "bbe0ba48f61a75468b8fa47d19568a4"
)

MAPPING = {
    k: list(v) for k, v in m9.CROSSWALKS["deep"].items()
}

TARGETS = [
    ("CD", "270492004", "First-degree AV block",
     ["1st degree AV block"]),
    ("HYP", "67741000119109", "LAE",
     ["Left atrial enlargement"]),
    ("HYP", "164873001", "LVH",
     ["Left ventricular hypertrophy"]),
]


def load(path, key, wanted):
    with np.load(path, allow_pickle=False) as z:
        ids = z[key].astype(str).tolist()
        labels = z["native_labels"].astype(str).tolist()
        classes = z["classes"].astype(str).tolist()
        native = z["native_probabilities"].astype(float)
        mapped = z["probabilities"].astype(float)

    assert len(ids) == len(set(ids)) == len(wanted)
    assert set(ids) == set(wanted)
    assert len(labels) == len(set(labels)) == 77
    assert native.shape == (len(ids), 77)
    assert classes == list(MAPPING)
    assert mapped.shape == (len(ids), len(classes))
    assert np.isfinite(native).all()
    assert ((native >= 0) & (native <= 1)).all()

    reconstructed = np.column_stack([
        native[:, [labels.index(s) for s in MAPPING[c]]]
        .max(axis=1)
        for c in classes
    ])

    np.testing.assert_allclose(
        reconstructed, mapped, atol=1e-7, rtol=0
    )

    index = {rid: i for i, rid in enumerate(ids)}
    order = [index[rid] for rid in wanted]

    print("PASS | Exact native aggregation", path)

    return labels, native[order], mapped[order]


def evaluate(out):
    with WEIGHT.open("rb") as f:
        assert hashlib.file_digest(
            f, "sha256"
        ).hexdigest() == WEIGHT_SHA

    print("PASS | Original DeepECG checkpoint SHA256")

    protocol = json.loads(
        (PTB / "protocol.json").read_text()
    )
    assert protocol["crosswalk"] == MAPPING
    assert protocol["aggregation"] == "maximum native score"

    # Reproduce the previously evaluated PTB-XL scores.
    py, _, _ = d.ev.read_ptb()

    with np.load(d.ev.PTB, allow_pickle=False) as z:
        pids = z["ecg_id"].astype(str).tolist()

    pl, pn, pp = load(
        PTB / "predictions.npz", "ecg_id", pids
    )

    np.testing.assert_allclose(
        [d.score(py[:, j], pp[:, j]) for j in range(2)],
        [0.882654, 0.856136],
        atol=1e-6, rtol=0
    )

    cohort = json.loads(
        (d.SOURCE / "cohort.json").read_text()
    )
    ids = [str(r) for r in cohort["record_ids"]]

    all_ids, full_y = d.ev.read_reference()
    index = {rid: i for i, rid in enumerate(all_ids)}
    gy = full_y[[index[rid] for rid in ids]]

    labels, native, mapped = load(
        GEORGIA, "record_id", ids
    )

    assert labels == pl

    np.testing.assert_allclose(
        [d.score(gy[:, j], mapped[:, j]) for j in range(2)],
        [0.947683, 0.955964],
        atol=1e-6, rtol=0
    )

    print("PASS | Both original DeepECG cohorts reproduced")

    # Restrict the analysis to the three fixed deficit partitions.
    codes = d.native_labels()
    rows = []

    for task, code, name, heads in TARGETS:
        j = d.ev.TASKS.index(task)
        allowed = set(d.ref.RULES[j][1].split())

        positive = np.array([
            codes[rid] & allowed == {code}
            for rid in ids
        ]) & (gy[:, j] == 1)

        negative = gy[:, j] == 0

        target = np.where(
            positive, 1,
            np.where(negative, 0, -1)
        )

        component = native[
            :, [labels.index(head) for head in heads]
        ].max(axis=1)

        parent = mapped[:, j]

        rows.append({
            "class": task,
            "diagnosis": name,
            "code": code,
            "positive": int(positive.sum()),
            "negative": int(negative.sum()),
            "native_AUROC": d.score(target, component),
            "superclass_AUROC": d.score(target, parent),
            "native_is_max_fraction": float(
                np.mean(
                    component[positive] == parent[positive]
                )
            ),
        })

    table = pd.DataFrame(rows)

    print("\n=== NATIVE DIAGNOSTIC HEADS ===")
    print(table.to_string(index=False))

    print("\n=== PTB-XL PREPROCESSING ===")
    print(json.dumps({
        k: v for k, v in protocol.items()
        if "spectral" in k or "noise" in k
    }, indent=2))

    configurations = [
        path for path in d.SOURCE.glob("*.json")
        if "deepecg" in path.name.lower()
    ]

    configs = {
        path.name: json.loads(path.read_text())
        for path in configurations
    }

    print("\n=== GEV8-B DEEPECG CONFIGURATION ===")
    print(json.dumps(configs, indent=2))

    if not configs:
        print("UNVERIFIED | Georgia preprocessing metadata")

    out.mkdir(parents=True, exist_ok=False)

    table.to_csv(out / "native_head_audit.csv", index=False)

    (out / "preprocessing_audit.json").write_text(
        json.dumps({
            "ptbxl": protocol,
            "external_configurations": configs,
        }, indent=2) + "\n"
    )

    print("PASS | Frozen native-to-superclass aggregation")
    print("PASS | No prediction or checkpoint modifications")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out:
        evaluate(args.out)
        return

    out = (
        Path("results/gev8e_deep_audit_v1")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.external_validation.georgia_deep_audit",
            "--out", str(out),
        ],
        inputs=[
            PTB / "predictions.npz",
            PTB / "protocol.json",
            GEORGIA,
            WEIGHT,
            d.ev.PTB,
            d.ev.REF,
            d.SOURCE / "cohort.json",
            *[
                p for p in d.SOURCE.glob("*.json")
                if "deepecg" in p.name.lower()
            ],
            *sorted(d.ref.ROOT.rglob("*.hea")),
            Path("experiments/external_validation/protocols/GEV8E.md"),
        ],
        outputs=[out],
        manifest_dir=Path("results/_provenance/gev8e"),
        seeds=[],
    )

    assert record["status"] == "completed"


if __name__ == "__main__":
    main()
