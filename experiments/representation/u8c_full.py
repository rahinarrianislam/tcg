"""Recover the frozen 373-record queue with per-record receipts."""

import argparse
import fcntl
import hashlib
import json
import math
import shutil
import sys
import time

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.representation import u8b_recovery as b
from experiments.representation.u8a_native_targets import snapshot

ROOT = b.ROOT
U8A = b.U8A
PILOT = ROOT / (
    "results/u8b_recovery_pilot_v1/"
    "20261228_235249_687011/pilot"
)
DOC = ROOT / "experiments/representation/protocols/U8C.md"
BASE = ROOT / "results/u8c_recovery_full_v1"
require = b.require


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, record):
    clean = {
        k: (
            None if isinstance(v, float)
            and not math.isfinite(v) else v
        )
        for k, v in record.items()
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def load_plan():
    queue = pd.read_csv(U8A / "targets/recovery_queue.csv")
    cohort = pd.read_csv(U8A / "targets/cohort.csv")

    expected = cohort.loc[
        (cohort.strat_fold <= 9) & ~cohort.tensor_present
    ]

    cols = [
        "ecg_id", "patient_id", "strat_fold", "filename_hr"
    ]

    plan = queue[cols].sort_values(
        "ecg_id"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        plan,
        expected[cols].sort_values(
            "ecg_id"
        ).reset_index(drop=True)
    )

    require(
        len(plan) == 373 and plan.ecg_id.is_unique,
        "Unexpected queue"
    )
    require(
        plan.strat_fold.between(1, 9).all(),
        "Forbidden fold"
    )

    plan["role"] = "recovery"
    plan["group"] = "locked_queue"

    return plan


def pilot_receipts(plan):
    gate = json.loads((PILOT / "gate.json").read_text())
    reports = pd.read_csv(PILOT / "pilot_results.csv")
    pilot_plan = pd.read_csv(PILOT.parent / "plan.csv")

    pd.testing.assert_frame_equal(
        pilot_plan, b.select_plan()
    )

    require(
        gate["historical_compatibility"] is True
        and gate["recovered"] == 16,
        "Pilot compatibility failed"
    )

    require(
        len(reports) == 20
        and reports.ecg_id.is_unique
        and reports.status.eq("success").all(),
        "Incomplete pilot"
    )

    require(
        set(reports.ecg_id) == set(pilot_plan.ecg_id),
        "Pilot identity mismatch"
    )

    control = reports[reports.role.eq("control")]

    require(
        len(control) == 4
        and control.control_pass.astype(str).eq("True").all()
        and control.anchor_match.astype(str).eq("True").all(),
        "Historical controls failed"
    )

    pilot = reports[reports.role.eq("recovery")]

    require(
        len(pilot) == 16
        and set(pilot.ecg_id) <= set(plan.ecg_id),
        "Pilot recovery mismatch"
    )

    require(
        set(pilot.ecg_id) == set(
            pilot_plan.loc[
                pilot_plan.role.eq("recovery"), "ecg_id"
            ]
        ),
        "Unexpected pilot recovery identities"
    )

    return {
        int(r["ecg_id"]): r
        for r in pilot.to_dict("records")
    }


def validate_archive(path, ecg_id):
    with np.load(path, allow_pickle=False) as z:
        require(
            int(z["ecg_id"].item()) == ecg_id
            and int(z["sampling_hz"].item()) == 360,
            "Archive identity mismatch"
        )

        require(
            tuple(z["leads"]) == b.LEADS,
            "Archive lead ordering mismatch"
        )

        peaks = z["qrs_samples"]
        n = len(peaks)

        require(
            peaks.ndim == 1 and n > 0
            and np.all(np.diff(peaks) > 0)
            and peaks[0] >= 90,
            "Invalid anchor sequence"
        )

        t = z["tensor"]
        base = z["baseline_mV"]
        rmse = z["rmse_mV"]

        require(
            t.shape == (12, 10, 3, n)
            and base.shape == rmse.shape == (12, n),
            "Archive dimension mismatch"
        )

        require(
            np.isfinite(t).all()
            and (t[:, :, 2, :] > 0).all()
            and np.isfinite(base).all()
            and np.isfinite(rmse).all()
            and (rmse >= 0).all(),
            "Invalid archive values"
        )

        require(
            z["converged"].shape == (12, n)
            and z["converged"].all()
            and z["fallback"].shape == (12, n),
            "Incomplete fits"
        )

        return {
            "beats": n,
            "median_rmse_uV": float(np.median(rmse)*1000),
            "p95_rmse_uV": float(np.quantile(rmse, .95)*1000),
            "fallbacks": int(z["fallback"].sum()),
            "over_old_cap": n > 33
        }


def verify_pilot_waveforms(path, row):
    from experiments.representation import hyp_twelve_lead as h5
    from experiments.optimization import extraction_compression as ac
    from wfdb.processing import xqrs_detect

    data = h5.read_record(row["filename_hr"])

    with np.load(path, allow_pickle=False) as z:
        peaks = z["qrs_samples"]

        for lead in b.HISTORICAL:
            detected = np.asarray(
                xqrs_detect(
                    sig=data[:, b.LEADS.index(lead)],
                    fs=360,
                    verbose=False
                ),
                dtype=np.int64
            )

            detected = detected[
                (detected >= 90)
                & (detected + 198 <= len(data))
            ]

            if len(detected):
                break

        np.testing.assert_array_equal(detected, peaks)

        n = len(peaks)

        decoded = np.stack([
            ac.waveform(
                b.unpack(
                    z["tensor"][j, :, :, k],
                    z["baseline_mV"][j, k]
                )
            )
            for j in range(12)
            for k in range(n)
        ]).reshape(12, n, 288)

        beats = np.stack(
            [data[q-90:q+198].T for q in peaks],
            axis=1
        )

        np.testing.assert_allclose(
            ac.rms(decoded-beats),
            z["rmse_mV"]*1000,
            atol=.01,
            rtol=1e-5
        )


def write_source_audit(path, records):
    """Atomically serialize and verify the source availability audit."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, indent=2) + chr(10))
    require(
        json.loads(tmp.read_text()) == records,
        "Source audit round trip failed"
    )
    tmp.replace(path)


def audit_sources(plan):
    """Account for unavailable waveforms before provenance locking."""
    records = []
    available = set()

    for index, row in plan.iterrows():
        paths = []
        missing = []

        try:
            paths = [
                Path(p).resolve()
                for p in b.source_files(plan.loc[[index]])
            ]
        except FileNotFoundError as exc:
            missing.append(str(exc.filename or exc))

        require(paths or missing, "Empty source inventory")

        present = [p for p in paths if p.is_file()]

        missing.extend(
            str(p) for p in paths if not p.is_file()
        )

        available.update(present)
        missing = sorted(set(missing))

        records.append({
            "ecg_id": int(row["ecg_id"]),
            "strat_fold": int(row["strat_fold"]),
            "available": not missing,
            "files": sorted(str(p) for p in present),
            "missing": missing,
            "error": (
                "Missing raw source: " + "; ".join(missing)
                if missing else ""
            )
        })

    require(
        len(records) == len(plan),
        "Incomplete source audit"
    )

    return records, sorted(available)


def worker(task):
    row, out, pilot = task
    out = Path(out)
    i = int(row["ecg_id"])

    path = out / "recovered" / f"tcg12_{i}.npz"
    receipt = out / "receipts" / f"{i}.json"

    # Resume only from a recorded, hash-verified result.
    if receipt.exists():
        r = json.loads(receipt.read_text())

        require(
            all(r[k] == row[k] for k in row),
            "Receipt identity mismatch"
        )

        if r["status"] == "success":
            require(
                path.is_file()
                and digest(path) == r["sha256"],
                "Receipt hash mismatch"
            )
            validate_archive(path, i)
        else:
            require(
                r["status"] == "failed"
                and not path.exists(),
                "Inconsistent failed receipt"
            )

        return r

    for orphan in (path, path.with_suffix(".tmp.npz")):
        if orphan.exists():
            orphan.rename(
                out / "orphans"
                / f"{time.time_ns()}_{orphan.name}"
            )

    if row.get("source_error"):
        require(
            pilot is None,
            "Previously recovered pilot source unavailable"
        )

        r = dict(
            row,
            status="failed",
            error=row["source_error"],
            source="unavailable_source",
            seconds=0.0
        )

        write_json(receipt, r)
        return json.loads(receipt.read_text())

    if pilot:
        source = PILOT / "recovered" / path.name
        quality = validate_archive(source, i)

        require(
            quality["beats"] == int(pilot["beats"]),
            "Pilot beat count mismatch"
        )

        np.testing.assert_allclose(
            quality["median_rmse_uV"],
            pilot["median_rmse_uV"],
            atol=1e-8,
            rtol=1e-8
        )

        verify_pilot_waveforms(source, row)

        tmp = path.with_suffix(".tmp.npz")
        shutil.copyfile(source, tmp)

        require(
            digest(tmp) == digest(source),
            "Pilot copy mismatch"
        )

        tmp.replace(path)

        r = dict(
            row,
            **quality,
            status="success",
            error="",
            source="verified_pilot",
            seconds=float(pilot["seconds"])
        )
    else:
        r = b.extract((row, str(out)))
        r["source"] = "direct"

    if r["status"] == "success":
        validate_archive(path, i)
        r["sha256"] = digest(path)
    else:
        require(
            not path.exists(),
            "Failed extraction left an archive"
        )

    write_json(receipt, r)

    return json.loads(receipt.read_text())


def summarize(plan, result, out):
    require(
        len(result) == 373
        and result.ecg_id.is_unique
        and set(result.ecg_id) == set(plan.ecg_id),
        "Incomplete recovery accounting"
    )

    success = set(
        result.loc[result.status.eq("success"), "ecg_id"]
    )
    failed = result.loc[result.status.eq("failed")]

    require(
        len(success) + len(failed) == 373,
        "Unexpected status"
    )

    names = {
        int(p.stem.split("_")[1])
        for p in (out / "recovered").glob("tcg12_*.npz")
    }

    require(names == success, "Recovered archive set mismatch")

    result.to_csv(out / "recovery_results.csv", index=False)
    failed.to_csv(out / "failures.csv", index=False)

    fold_summary = result.groupby(
        ["strat_fold", "status"]
    ).size().unstack(fill_value=0)

    fold_summary.to_csv(out / "fold_summary.csv")

    v = pd.read_csv(U8A / "targets/vocabulary.csv")
    rows = []

    # Only training and development labels are accessed.
    for split in ("train", "development"):
        with np.load(
            U8A / f"targets/{split}_targets.npz",
            allow_pickle=False
        ) as z:
            pos = z["target"] & z["eligible"]

            available = z["tensor_present"] | np.isin(
                z["ecg_id"], list(success)
            )

            for j, code in enumerate(z["codes"]):
                rows.append(dict(
                    split=split,
                    code=str(code),
                    total=int(pos[:, j].sum()),
                    before=int(
                        (pos[:, j] & z["tensor_present"]).sum()
                    ),
                    after=int((pos[:, j] & available).sum()),
                    missing=int((pos[:, j] & ~available).sum())
                ))

    support = pd.DataFrame(rows)
    support.to_csv(
        out / "support_after_recovery.csv", index=False
    )

    print("=== RECOVERY BY FOLD ===")
    print(fold_summary.to_string())

    print("=== RHYTHM COVERAGE AFTER RECOVERY ===")
    print(
        support[
            support.code.isin(v.loc[v.rhythm, "code"])
        ].to_string(index=False)
    )

    print("=== EXTRACTION QUALITY ===")

    good = result[result.status.eq("success")]

    if len(good):
        print(
            good[[
                "beats",
                "median_rmse_uV",
                "p95_rmse_uV",
                "fallbacks"
            ]].describe().round(3).to_string()
        )

        print(
            "Above historical 33-beat cap:",
            int(good.over_old_cap.sum())
        )

    if len(failed):
        print("=== FAILURES ===")
        print(
            failed[
                ["ecg_id", "strat_fold", "error"]
            ].to_string(index=False)
        )

    pd.testing.assert_frame_equal(
        pd.read_csv(U8A / "tensor_inventory.csv"),
        snapshot()
    )

    write_json(out / "DONE.json", {
        "attempted": 373,
        "success": len(success),
        "failed": len(failed),
        "pilot_reused": int(
            result.source.eq("verified_pilot").sum()
        )
    })

    print("PASS | Original inventory unchanged; no fold-10 extraction")
    print("PASS | All 373 records accounted for")
    print("DONE |", out.relative_to(ROOT))


def evaluate(out, plan_path, workers):
    from experiments.optimization import extraction_compression as ac

    pd.testing.assert_frame_equal(
        pd.read_csv(U8A / "tensor_inventory.csv"),
        snapshot()
    )

    plan = pd.read_csv(plan_path)

    pd.testing.assert_frame_equal(plan, load_plan())

    pilot = pilot_receipts(plan)
    ac.verify_mathematics()

    out.mkdir(parents=True, exist_ok=True)

    for name in ("recovered", "receipts", "orphans"):
        (out / name).mkdir(exist_ok=True)

    records = []

    source_audit = json.loads(
        (plan_path.parent / "source_availability.json").read_text()
    )

    current_audit, _ = audit_sources(plan)

    require(
        source_audit == current_audit,
        "Source availability changed after locking"
    )

    source_errors = {
        r["ecg_id"]: r["error"]
        for r in source_audit
    }

    tasks = [
        (
            dict(
                r,
                source_error=source_errors[int(r["ecg_id"])]
            ),
            str(out),
            pilot.get(int(r["ecg_id"]))
        )
        for r in plan.to_dict("records")
    ]

    # Verify and reuse the sixteen pilot records first.
    for task in tasks:
        if task[2] is not None:
            records.append(worker(task))

    print("PASS | Verified pilot reuse", len(records))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(worker, t)
            for t in tasks
            if t[2] is None
        ]

        for future in as_completed(futures):
            r = future.result()
            records.append(r)
            n = len(records)

            if r["status"] == "failed":
                print(
                    "FAILED |", r["ecg_id"], r["error"],
                    flush=True
                )

            if n % 10 == 0 or n == 373:
                recovered = sum(
                    x["status"] == "success"
                    for x in records
                )

                print(
                    f"Processed {n}/373 | recovered {recovered}",
                    flush=True
                )

                pd.DataFrame(records).to_csv(
                    out / "progress.csv", index=False
                )

    summarize(
        plan,
        pd.DataFrame(records).sort_values(
            "ecg_id"
        ).reset_index(drop=True),
        out
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--plan", type=Path)
    a = p.parse_args()

    require(1 <= a.workers <= 4, "Use 1–4 processes")

    if a.out is not None:
        evaluate(a.out, a.plan, a.workers)
        return

    from reproducibility.provenance import (
        run,
        source_inventory,
        inventory,
        environment,
        fingerprint
    )

    plan = load_plan()
    pilot_receipts(plan)

    if a.resume is None:
        base = BASE / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        base.mkdir(parents=True, exist_ok=False)
        plan.to_csv(base / "plan.csv", index=False)

    else:
        base = a.resume.resolve()

        require(
            base.parent == BASE.resolve(),
            "Invalid resume directory"
        )

        pd.testing.assert_frame_equal(
            pd.read_csv(base / "plan.csv"), plan
        )

    out = base / "full"

    require(
        not (out / "DONE.json").exists(),
        "Recovery already complete"
    )

    print("RUN:", base.relative_to(ROOT), flush=True)

    inputs = [
        base / "plan.csv",
        DOC,
        PILOT,
        PILOT.parent / "plan.csv",
        U8A / "tensor_inventory.csv",
        U8A / "targets/cohort.csv",
        U8A / "targets/recovery_queue.csv",
        U8A / "targets/train_targets.npz",
        U8A / "targets/development_targets.npz",
        U8A / "targets/vocabulary.csv"
    ]


    with (base / ".lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        source_audit, available_files = audit_sources(plan)
        audit_path = base / "source_availability.json"

        if a.resume is None:
            write_source_audit(audit_path, source_audit)
        else:
            require(
                json.loads(audit_path.read_text()) == source_audit,
                "Source availability changed; start a new run"
            )

        missing = [
            r for r in source_audit if not r["available"]
        ]

        print("=== LOCKED RAW SOURCE INVENTORY ===")
        print("Total recordings:", len(source_audit))
        print("Available:", len(source_audit) - len(missing))
        print("Unavailable:", len(missing))

        for r in missing:
            print(
                "UNAVAILABLE |",
                r["ecg_id"],
                "fold", r["strat_fold"],
                r["error"]
            )

        require(
            not (
                {r["ecg_id"] for r in missing}
                & set(pilot_receipts(plan))
            ),
            "Previously verified pilot source unavailable"
        )

        inputs += available_files + [audit_path]

        recipe = dict(
            sources=fingerprint(source_inventory(ROOT)),
            inputs=fingerprint(inventory(inputs, ROOT)),
            environment=fingerprint(environment())
        )

        recipe_path = base / "recipe.json"

        if a.resume is None:
            write_json(recipe_path, recipe)
        else:
            require(
                json.loads(recipe_path.read_text()) == recipe,
                "Resume recipe changed; start a new run"
            )

        record = run(
            ROOT,
            [
                sys.executable,
                "-B", "-u", "-m",
                "experiments.representation.u8c_full",
                "--out", str(out),
                "--plan", str(base / "plan.csv"),
                "--workers", str(a.workers)
            ],
            inputs=inputs + [recipe_path],
            outputs=[out],
            manifest_dir=ROOT / "results/_provenance/u8c",
            seeds=[]
        )

        require(
            record["status"] == "completed",
            record["status"]
        )


if __name__ == "__main__":
    main()
