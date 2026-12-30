"""Attribute commercial AUROC differences to diagnostic codes."""

import ast
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.commercial_benchmarks import m3_paired as m3
from reproducibility.provenance import run


M6 = Path(
    'results/native_ssl_comparison'
)
M5 = Path(
    'results/ssl_clinical_benchmark'
)
ARCHIVE = M6 / "matched_predictions.npz"

AUDIT = Path(
    "results/diagnostic_label_audit/recording_label_audit.csv"
)

PTB = Path("ptb-xl/1.0.3")
DATABASE = PTB / "ptbxl_database.csv"
STATEMENTS = PTB / "scp_statements.csv"

ROOT = Path("results/m8a_auc_decomposition_v1")
CLASSES = ("CD", "HYP", "MI", "NORM", "STTC")
REFERENCES = ("GE_12SL_all", "Glasgow_all")


def locate(name):
    hits = list(m3.M.rglob(f"{name}_ensemble.npz"))
    assert len(hits) == 1, hits
    return hits[0]


def concordance(positive, negative):
    negative = np.sort(negative)

    lower = np.searchsorted(
        negative, positive, side="left"
    )
    upper = np.searchsorted(
        negative, positive, side="right"
    )

    return (lower + upper) / (2 * len(negative))


def selftest():
    rng = np.random.default_rng(42)

    for _ in range(100):
        p = rng.integers(0, 10, 25)
        n = rng.integers(0, 10, 100)

        expected = roc_auc_score(
            np.r_[np.ones(len(p)), np.zeros(len(n))],
            np.r_[p, n],
        )

        np.testing.assert_allclose(
            concordance(p, n).mean(), expected,
            atol=1e-12,
        )

    print("PASS | 100 AUROC decomposition tests")


def groups_for_class(codes, statements, cls):
    known = set(statements.index[
        (statements.diagnostic == 1) &
        (statements.diagnostic_class == cls)
    ])

    groups = []

    for record in codes:
        positive = sorted(
            code for code, likelihood in record.items()
            if code in known and float(likelihood) > 0
        )

        groups.append(
            "|".join(positive) or "UNRESOLVED"
        )

    return np.array(groups)


def worker(out):
    selftest()

    with np.load(ARCHIVE, allow_pickle=False) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        y = z["actual"]
        mask = z["eligible"].astype(bool)
        ssl = z["probabilities"]
        native = z["native_ge"].astype(bool)
        selected = z["selected"].astype(bool)

        assert tuple(z["classes"]) == CLASSES
        assert tuple(z["rules"]) == (
            "strict", "extended", "full"
        )

    assert len(ids) == 2146
    assert len(np.unique(patients)) == 1917
    assert np.all(np.diff(ids) > 0)

    audit = pd.read_csv(
        AUDIT, keep_default_na=False
    ).set_index("ecg_id").loc[ids]

    database = pd.read_csv(
        DATABASE,
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
            "scp_codes",
        ],
    ).set_index("ecg_id").loc[ids]

    np.testing.assert_array_equal(
        database.patient_id, patients
    )

    np.testing.assert_array_equal(
        audit.patient_id, patients
    )

    assert (database.strat_fold == 9).all()
    assert (audit.strat_fold == 9).all()

    predictions = {
        name: m3.load(
            m3.M, name, ids, patients, y, mask
        )
        for name in REFERENCES
    }

    reference = pd.read_csv(M5 / "classification.csv")

    statements = pd.read_csv(
        STATEMENTS, index_col=0
    )

    codes = [
        ast.literal_eval(value)
        for value in database.scp_codes
    ]

    rows = []
    native_rows = []

    for c, cls in enumerate(CLASSES):
        positive = mask[:, c] & (y[:, c] == 1)
        negative = mask[:, c] & (y[:, c] == 0)

        groups = groups_for_class(
            codes, statements, cls
        )

        if cls == "HYP":
            groups = audit.positive_hyp_codes.to_numpy(
                dtype=str
            )

        assert positive.any()
        assert negative.any()

        pidx = np.flatnonzero(positive)
        group = groups[pidx]

        a = concordance(
            ssl[positive, c], ssl[negative, c]
        )

        partitions = {
            "signature": group,
        }

        unresolved = np.isin(
            group, ["", "UNRESOLVED"]
        ).sum()

        print(
            "CODE AUDIT |", cls,
            "positives", len(pidx),
            "unresolved", unresolved,
        )

        if cls == "HYP":
            assert unresolved == 0

            lvh = np.array([
                "LVH" in value.split("|")
                for value in group
            ])

            assert lvh.sum() == 210
            assert (~lvh).sum() == 58

            partitions["LVH_partition"] = np.where(
                lvh, "LVH_any", "non_LVH"
            )

        for name, prediction in predictions.items():
            b = concordance(
                prediction[positive, c],
                prediction[negative, c],
            )

            for model, observed in (
                ("C_ssl", a.mean()),
                (name, b.mean()),
            ):
                expected = reference.loc[
                    (reference.model == model) &
                    (reference["class"] == cls),
                    "AUROC",
                ].iloc[0]

                np.testing.assert_allclose(
                    observed, expected,
                    atol=1e-6,
                    rtol=0,
                )

            for partition, labels in partitions.items():
                contributions = []

                for label in np.unique(labels):
                    u = labels == label

                    contribution = (
                        (a[u] - b[u]).sum() / len(a)
                    )

                    contributions.append(contribution)

                    rows.append({
                        "class": cls,
                        "reference": name,
                        "partition": partition,
                        "group": label,
                        "n_positive": int(u.sum()),
                        "TCG_concordance": a[u].mean(),
                        "reference_concordance": b[u].mean(),
                        "difference": (a[u] - b[u]).mean(),
                        "class_AUROC_contribution": contribution,
                        "macro_AUROC_contribution": contribution / 5,
                    })

                np.testing.assert_allclose(
                    sum(contributions),
                    a.mean() - b.mean(),
                    atol=1e-12,
                )

        # Native GE and TCG fixed-threshold disagreements.
        for r, rule in enumerate(
            ("strict", "extended", "full")
        ):
            eligible = selected[:, r] & mask[:, c]

            ge = native[:, r, c]
            tcg = ssl[:, c] >= 0.5
            target = y[:, c] == 1

            gc = ge == target
            tc = tcg == target

            subgroups = [
                ("all_positive", eligible & positive),
                ("all_negative", eligible & negative),
            ]

            for label in np.unique(group):
                subgroups.append((
                    f"positive:{label}",
                    eligible & positive & (groups == label),
                ))

            if cls == "HYP":
                lvh_full = np.array([
                    "LVH" in value.split("|")
                    for value in groups
                ])

                for label, inside in (
                    ("LVH_any", lvh_full),
                    ("non_LVH", ~lvh_full),
                ):
                    subgroups.append((
                        label,
                        eligible & positive & inside,
                    ))

            for label, u in subgroups:
                if not u.any():
                    continue

                native_rows.append({
                    "rule": rule,
                    "class": cls,
                    "group": label,
                    "n": int(u.sum()),
                    "both_correct": int((u & gc & tc).sum()),
                    "TCG_only_correct": int((u & tc & ~gc).sum()),
                    "GE_only_correct": int((u & gc & ~tc).sum()),
                    "both_wrong": int((u & ~gc & ~tc).sum()),
                })

    table = pd.DataFrame(rows)
    disagreement = pd.DataFrame(native_rows)

    out.mkdir(parents=True, exist_ok=False)

    table.to_csv(
        out / "auc_decomposition.csv", index=False
    )

    disagreement.to_csv(
        out / "native_disagreement.csv", index=False
    )

    summary = table.loc[
        (table.partition == "signature") &
        table["class"].isin(["CD", "HYP"]) &
        (table.reference == "GE_12SL_all")
    ]

    columns = [
        "class", "group", "n_positive",
        "TCG_concordance", "reference_concordance",
        "class_AUROC_contribution",
    ]

    print("=== LARGEST CD/HYP AUROC DEFICITS ===")

    print(
        summary.sort_values(
            "class_AUROC_contribution"
        ).head(12)[columns].round(6).to_string(index=False)
    )

    print("=== HYP LVH DECOMPOSITION ===")

    print(
        table.loc[
            table.partition == "LVH_partition"
        ].round(6).to_string(index=False)
    )

    print("=== NATIVE GE DISAGREEMENTS | STRICT ===")

    print(
        disagreement.loc[
            (disagreement.rule == "strict") &
            disagreement.group.isin([
                "all_positive", "LVH_any", "non_LVH"
            ])
        ].to_string(index=False)
    )

    print("PASS | Original M5 AUROCs reproduced")
    print("PASS | All subgroup contributions close exactly")
    print("PASS | No model or threshold modifications")
    print("DONE |", out)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(Path(sys.argv[1]))
    else:
        out = Path("results/diagnostic_auc_decomposition")

        record = run(
            Path.cwd(),
            [
                sys.executable, "-B", "-u",
                "-m", __spec__.name, str(out),
            ],
            [
                ARCHIVE,
                AUDIT,
                DATABASE,
                STATEMENTS,
                M5 / "classification.csv",
                *(locate(name) for name in REFERENCES),
            ],
            [out],
            "results/_provenance",
            seeds=[42],
        )

        assert record["status"] == "completed"
