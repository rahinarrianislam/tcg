"""Lock and audit historical and recovered TCG representations."""

import argparse
import json
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.representation import u8c_full as c
from reproducibility.provenance import run

ROOT = c.ROOT
OLD = c.b.OLD
U8A = c.U8A

RECOVERY = ROOT / (
    "results/u8c_recovery_full_v1/"
    "20261229_000741_306725/full"
)

DOC = ROOT / "experiments/representation/protocols/U8D.md"
require = c.require


def inspect_archive(path, ecg_id):
    with np.load(path, allow_pickle=False) as z:
        require(
            int(z["ecg_id"].item()) == ecg_id,
            "ECG identity mismatch"
        )

        require(
            int(z["sampling_hz"].item()) == 360,
            "Sampling rate mismatch"
        )

        names = [str(x).casefold() for x in z["leads"]]
        expected = [x.casefold() for x in c.b.LEADS]

        require(
            len(names) == 12
            and len(set(names)) == 12
            and set(names) == set(expected),
            "Invalid lead inventory"
        )

        order = [names.index(x) for x in expected]

        peaks = z["qrs_samples"]
        n = len(peaks)

        require(
            peaks.ndim == 1
            and n > 0
            and np.all(np.diff(peaks) > 0)
            and peaks[0] >= 90
            and peaks[-1] + 198 <= 3600,
            "Invalid QRS anchors"
        )

        tensor = z["tensor"]
        baseline = z["baseline_mV"]
        rmse = z["rmse_mV"]
        converged = z["converged"]

        require(
            tensor.shape == (12, 10, 3, n)
            and baseline.shape == (12, n)
            and rmse.shape == (12, n)
            and converged.shape == (12, n),
            "Invalid archive dimensions"
        )

        require(
            np.isfinite(tensor).all()
            and np.isfinite(baseline).all()
            and np.isfinite(rmse).all()
            and (rmse >= 0).all()
            and (tensor[:, :, 2, :] > 0).all(),
            "Invalid numerical representation"
        )

        return dict(
            beats=n,
            median_rmse_uV=float(np.median(rmse)*1000),
            p95_rmse_uV=float(np.quantile(rmse, .95)*1000),
            max_rmse_uV=float(rmse.max()*1000),
            convergence_fraction=float(converged.mean()),
            lead_permutation=json.dumps(order)
        )


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)

    pd.testing.assert_frame_equal(
        pd.read_csv(U8A / "tensor_inventory.csv"),
        c.snapshot()
    )

    cohort = pd.read_csv(U8A / "targets/cohort.csv")

    cohort = cohort.loc[
        cohort.strat_fold.between(1, 9)
    ].copy()

    require(
        len(cohort) == 19601
        and cohort.ecg_id.is_unique,
        "Unexpected cohort"
    )

    require(
        cohort.groupby("patient_id").strat_fold.nunique().max() == 1,
        "Patient leakage"
    )

    require(
        pd.api.types.is_bool_dtype(cohort.tensor_present),
        "Invalid inventory flag"
    )

    recovery = pd.read_csv(
        RECOVERY / "recovery_results.csv"
    )

    require(
        len(recovery) == 373 and recovery.ecg_id.is_unique,
        "Unexpected recovery inventory"
    )

    missing_ids = set(
        cohort.loc[~cohort.tensor_present, "ecg_id"]
    )

    require(
        set(recovery.ecg_id) == missing_ids,
        "Recovery cohort differs from U8-A"
    )

    completed = json.loads(
        (RECOVERY / "DONE.json").read_text()
    )

    require(
        completed["success"] == 367
        and completed["failed"] == 6,
        "Unexpected completion accounting"
    )

    recovered = recovery.set_index("ecg_id")

    rows = []

    for i, row in enumerate(
        cohort.itertuples(index=False), 1
    ):
        ecg_id = int(row.ecg_id)

        entry = dict(
            ecg_id=ecg_id,
            patient_id=row.patient_id,
            strat_fold=int(row.strat_fold),
            split=(
                "train" if row.strat_fold <= 7
                else "development" if row.strat_fold == 8
                else "validation"
            )
        )

        if row.tensor_present:
            path = OLD / f"tcg12_{ecg_id}.npz"
            entry["source"] = "historical"

        else:
            result = recovered.loc[ecg_id]

            if result["status"] == "failed":
                rows.append(dict(
                    entry,
                    source=str(result["source"]),
                    available=False,
                    archive="",
                    sha256="",
                    error=str(result["error"])
                ))
                continue

            require(
                result["status"] == "success",
                "Unexpected recovery status"
            )

            path = (
                RECOVERY / "recovered"
                / f"tcg12_{ecg_id}.npz"
            )

            receipt = json.loads(
                (
                    RECOVERY / "receipts"
                    / f"{ecg_id}.json"
                ).read_text()
            )

            require(
                int(receipt["ecg_id"]) == ecg_id
                and receipt["status"] == "success",
                "Invalid recovery receipt"
            )

            require(
                c.digest(path) == receipt["sha256"],
                "Recovery hash mismatch"
            )

            c.validate_archive(path, ecg_id)
            entry["source"] = "recovered"

        require(path.is_file(), f"Missing archive: {path}")

        entry.update(
            available=True,
            archive=str(path.relative_to(ROOT)),
            sha256=c.digest(path),
            error=""
        )

        entry.update(inspect_archive(path, ecg_id))
        rows.append(entry)

        if i % 1000 == 0:
            print(f"Audited {i}/{len(cohort)}", flush=True)

    registry = pd.DataFrame(rows).sort_values("ecg_id")

    counts = registry.groupby(
        ["split", "available"]
    ).size().unstack(fill_value=0)

    print("=== U8-D | LOCKED COHORT ===")
    print(counts.to_string())

    require(
        registry.available.sum() == 19595,
        "Unexpected available count"
    )

    require(
        registry.source.eq("historical").sum() == 19228
        and registry.source.eq("recovered").sum() == 367,
        "Unexpected source counts"
    )

    require(
        registry.loc[
            ~registry.available, "strat_fold"
        ].le(7).all(),
        "Development or validation coverage failure"
    )

    registry.to_csv(out / "registry.csv", index=False)

    registry.loc[~registry.available].to_csv(
        out / "unavailable.csv", index=False
    )

    good = registry[registry.available].copy()

    quality = good.groupby(
        ["source", "split"]
    ).agg(
        recordings=("ecg_id", "size"),
        median_beats=("beats", "median"),
        median_rmse_uV=("median_rmse_uV", "median"),
        p95_record_median_uV=(
            "median_rmse_uV",
            lambda x: x.quantile(.95)
        ),
        median_within_record_p95_uV=(
            "p95_rmse_uV", "median"
        ),
        mean_convergence=("convergence_fraction", "mean")
    ).reset_index()

    quality.to_csv(
        out / "quality_by_source.csv", index=False
    )

    print("=== MATCHED REPRESENTATION QUALITY ===")
    print(quality.round(5).to_string(index=False))

    vocab = pd.read_csv(
        U8A / "targets/vocabulary.csv"
    )

    rhythm_codes = set(vocab.loc[vocab.rhythm, "code"])
    indexed = registry.set_index("ecg_id")

    support_rows = []
    rhythm_rows = []

    for split in ("train", "development"):
        with np.load(
            U8A / f"targets/{split}_targets.npz",
            allow_pickle=False
        ) as z:
            aligned = indexed.loc[z["ecg_id"]]

            require(
                set(z["ecg_id"]) == set(
                    registry.loc[
                        registry.split.eq(split), "ecg_id"
                    ]
                ),
                "Target inventory mismatch"
            )

            np.testing.assert_array_equal(
                aligned.patient_id.to_numpy(),
                z["patient_id"]
            )

            np.testing.assert_array_equal(
                aligned.strat_fold.to_numpy(),
                z["fold"]
            )

            available = aligned.available.to_numpy()
            patients = z["patient_id"]

            for j, code in enumerate(z["codes"]):
                code = str(code)

                eligible = z["eligible"][:, j]
                positive = z["target"][:, j] & eligible

                negative = ~z["target"][:, j] & eligible
                retained = positive & available

                support_rows.append(dict(
                    split=split,
                    code=code,
                    total_positive=int(positive.sum()),
                    available_positive=int(retained.sum()),
                    available_negative=int(
                        (negative & available).sum()
                    ),
                    positive_patients=len(
                        np.unique(patients[retained])
                    ),
                    missing_positive=int(
                        (positive & ~available).sum()
                    )
                ))

                if code in rhythm_codes:
                    for source in ("historical", "recovered"):
                        mask = retained & aligned.source.eq(
                            source
                        ).to_numpy()

                        q = aligned.loc[mask]

                        rhythm_rows.append(dict(
                            split=split,
                            code=code,
                            source=source,
                            recordings=len(q),
                            median_rmse_uV=(
                                q.median_rmse_uV.median()
                            ),
                            p95_record_median_uV=(
                                q.median_rmse_uV.quantile(.95)
                            ),
                            median_beats=q.beats.median()
                        ))

    support = pd.DataFrame(support_rows)
    rhythm = pd.DataFrame(rhythm_rows)

    require(
        len(support) == 142
        and support.groupby("split").code.nunique().eq(71).all(),
        "Incomplete native statement coverage"
    )

    support.to_csv(
        out / "statement_support.csv", index=False
    )

    rhythm.to_csv(
        out / "quality_by_rhythm.csv", index=False
    )

    print("=== RHYTHM REPRESENTATION QUALITY ===")

    print(
        rhythm.loc[
            rhythm.split.eq("train")
        ].round(4).to_string(index=False)
    )

    print("=== RARE NATIVE STATEMENTS ===")

    rare = support.loc[
        support.positive_patients < 20
    ].sort_values(["split", "positive_patients", "code"])

    print(rare.to_string(index=False))

    print("=== REMAINING UNAVAILABLE RECORDINGS ===")

    print(
        registry.loc[
            ~registry.available,
            ["ecg_id", "strat_fold", "source", "error"]
        ].to_string(index=False)
    )

    pd.testing.assert_frame_equal(
        pd.read_csv(U8A / "tensor_inventory.csv"),
        c.snapshot()
    )

    summary = dict(
        total=19601,
        historical=19228,
        recovered=367,
        available=19595,
        unavailable=6,
        statement_count=71,
        registry_sha256=c.digest(out / "registry.csv")
    )

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + chr(10)
    )

    print("PASS | Patient-separated registry")
    print("PASS | All 71 native statements retained")
    print("PASS | Original tensor inventory unchanged")
    print("PASS | No fold-9 labels or fold-10 inputs")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        evaluate(args.out)
        return

    out = (
        ROOT / "results/u8d_inventory_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u8d_inventory",
            "--out", str(out)
        ],
        inputs=[
            OLD,
            U8A / "tensor_inventory.csv",
            U8A / "targets",
            RECOVERY,
            DOC
        ],
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u8d",
        seeds=[]
    )

    require(
        record["status"] == "completed",
        record["status"]
    )


if __name__ == "__main__":
    main()
