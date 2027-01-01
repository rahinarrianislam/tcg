"""Frozen U23 held-out twelve-lead extraction."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.representation import hyp_twelve_lead as h5
from experiments.representation import u8b_recovery as recovery
from experiments.optimization import extraction_compression as ac


OUT = Path("results/heldout_u23/v1/extraction")
DATA = Path("ptb-xl/1.0.3")
BUNDLE = Path("results/signed_morphology_inference/v1")

FOLD = 10
LEADS = tuple(h5.LEADS)
HISTORICAL = tuple(h5.EXISTING)

COMPONENTS = (
    "P+", "P-", "Q+", "Q-", "R+",
    "R-", "S+", "S-", "T+", "T-",
)

FIELDS = ("weight_mV", "midpoint_ms", "spread_ms")

FROZEN = {
    "physiological_model.pt":
        "4f163fe8c36eaca24c1860d3e715ebc734b794b69df0bdff5c5aa301d04e3529",
    "variability_heads.pt":
        "be94f5f9fd012fb7433017a7b6e4a9c8b10765d56996670009a520c13a6191bb",
    "rhythm_summary_heads.pt":
        "c5606a00bb22985a834d114cf1d8894aca72f4d6a95d57b3b874634ea343e691",
    "signed_morphology_heads.pt":
        "7fd6d52800dd1011b4bfc69ecece42c69f1c3d6d2f2860c51367937f701c54fc",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, default=str)
    )
    os.replace(temporary, path)


def validate(path, ecg_id):
    with np.load(path, allow_pickle=False) as z:
        require(
            int(z["ecg_id"]) == ecg_id,
            "ECG identity mismatch",
        )

        require(
            tuple(z["leads"].astype(str)) == LEADS,
            "Lead order mismatch",
        )

        require(
            tuple(z["components"].astype(str)) == COMPONENTS,
            "Component order mismatch",
        )

        require(
            tuple(z["fields"].astype(str)) == FIELDS,
            "Parameter order mismatch",
        )

        peaks = z["qrs_samples"]
        n = len(peaks)

        require(1 <= n <= 33, "Unsupported beat count")
        require(
            np.all(np.diff(peaks) > 0),
            "Invalid beat ordering",
        )

        require(
            float(z["sampling_hz"]) == 360,
            "Unexpected sampling frequency",
        )

        x = z["tensor"]
        baseline = z["baseline_mV"]
        rmse = z["rmse_mV"]

        require(
            x.shape == (12, 10, 3, n),
            "Invalid tensor dimensions",
        )

        require(
            baseline.shape == rmse.shape == (12, n),
            "Invalid parameter dimensions",
        )

        require(
            np.isfinite(x).all()
            and np.isfinite(baseline).all()
            and np.isfinite(rmse).all(),
            "Nonfinite parameters",
        )

        require(
            (x[:, :, 2, :] > 0).all(),
            "Invalid component spread",
        )

        require(
            z["converged"].shape == (12, n)
            and z["converged"].all(),
            "Nonconverged fits",
        )

        return {
            "beats": n,
            "median_rmse_uV": float(np.median(rmse) * 1000),
            "p95_rmse_uV": float(np.quantile(rmse, .95) * 1000),
            "extraction_method": str(z["extraction_method"].item()),
        }


def historical(row, destination):
    """Preserve historical three-lead fits and extract nine new leads."""

    ecg_id = int(row["ecg_id"])
    original = h5.load_original(ecg_id)

    peaks = np.asarray(original["qrs_samples"], dtype=int)
    n = len(peaks)

    require(1 <= n <= 33, "Unsupported historical beat count")

    require(
        original["tensor"].shape == (3, 10, 3, n),
        "Invalid historical dimensions",
    )

    require(
        original["converged"].all(),
        "Nonconverged historical tensor",
    )

    x = h5.read_record(row["filename_hr"])
    h5.verify_alignment(x, original)

    tensor = np.empty((12, 10, 3, n))
    baseline = np.empty((12, n))
    rmse = np.empty((12, n))
    converged = np.zeros((12, n), dtype=bool)
    fallback = np.zeros_like(converged)

    for k, lead in enumerate(HISTORICAL):
        j = LEADS.index(lead)

        tensor[j] = original["tensor"][k]
        baseline[j] = original["baseline_mV"][k]
        rmse[j] = original["rmse_mV"][k]
        converged[j] = original["converged"][k]

    for lead in LEADS:
        if lead in HISTORICAL:
            continue

        j = LEADS.index(lead)

        for k, q in enumerate(peaks):
            beat = x[q-90:q+198, j]

            require(
                beat.shape == (288,),
                "Invalid waveform window",
            )

            _, fit = ac.timed_fit(beat, "A2")

            if not fit["converged"]:
                fallback[j, k] = True
                _, fit = ac.timed_fit(beat, "base")

            require(
                bool(fit["converged"]),
                "Nonconverged additional lead",
            )

            p = np.asarray(fit["params"])

            require(
                p.shape == (31,) and np.isfinite(p).all(),
                "Invalid fitted parameters",
            )

            tensor[j, :, :, k] = recovery.pack(p)
            baseline[j, k] = p[30]
            rmse[j, k] = fit["rmse_mV"]
            converged[j, k] = True

            np.testing.assert_allclose(
                ac.rms(ac.waveform(p) - beat),
                rmse[j, k] * 1000,
                atol=.01,
                rtol=1e-5,
            )

    temporary = destination.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary,
        ecg_id=ecg_id,
        tensor=tensor,
        baseline_mV=baseline,
        rmse_mV=rmse,
        converged=converged,
        fallback=fallback,
        qrs_samples=peaks,
        leads=np.asarray(LEADS),
        components=np.asarray(COMPONENTS),
        fields=np.asarray(FIELDS),
        sampling_hz=360,
        extraction_method=np.asarray(
            "historical_3lead_plus_A2_with_base_fallback"
        ),
    )

    validate(temporary, ecg_id)
    temporary.replace(destination)


def worker(row):
    started = time.perf_counter()
    ecg_id = int(row["ecg_id"])

    receipt = OUT / "receipts" / f"{ecg_id}.json"

    report = {
        "ecg_id": ecg_id,
        "patient_id": int(row["patient_id"]),
        "fold": FOLD,
        "status": "failed",
    }

    try:
        if not row["source_available"]:
            report["status"] = "missing_source"
            report["error"] = "High-resolution recording unavailable"
            return report

        for suffix in (".hea", ".dat"):
            path = DATA / (row["filename_hr"] + suffix)

            report["source_" + suffix[1:] + "_sha256"] = digest(path)

        path = OUT / "tensors" / f"tcg12_{ecg_id}.npz"

        if path.exists():
            validate(path, ecg_id)

        else:
            try:
                historical(row, path)

            except Exception as exc:
                report["historical_error"] = repr(exc)

                recovered = (
                    OUT / "recovered" / f"tcg12_{ecg_id}.npz"
                )

                if not recovered.exists():
                    recovery_row = dict(row)
                    recovery_row["role"] = "recovery"

                    result = recovery.extract(
                        (recovery_row, OUT)
                    )

                    report["recovery_report"] = result

                    require(
                        result["status"] == "success",
                        result.get("error", "Recovery failed"),
                    )

                validate(recovered, ecg_id)
                recovered.replace(path)

        report.update(validate(path, ecg_id))
        report["archive"] = str(path)
        report["archive_sha256"] = digest(path)
        report["status"] = "success"

    except Exception as exc:
        report["error"] = repr(exc)

    finally:
        report["seconds"] = time.perf_counter() - started
        write_json(receipt, report)

    return report


def preflight():
    require(
        tuple(recovery.LEADS) == LEADS,
        "Recovery lead order changed",
    )

    require(
        tuple(recovery.HISTORICAL) == HISTORICAL,
        "Recovery historical lead order changed",
    )

    require(
        (ac.fit.FS, ac.fit.PRE, ac.fit.POST) == (360, 90, 198),
        "Historical extraction configuration changed",
    )

    for name, expected in FROZEN.items():
        require(
            digest(BUNDLE / name) == expected,
            f"Frozen model changed: {name}",
        )

    ac.verify_mathematics()

    print("PASS | Frozen U23 checkpoint hashes")
    print("PASS | Historical extraction configuration")


def cohort():
    df = pd.read_csv(
        DATA / "ptbxl_database.csv",
        usecols=[
            "ecg_id",
            "patient_id",
            "strat_fold",
            "filename_hr",
        ],
    )

    selected = df[df.strat_fold == FOLD].copy()

    require(
        len(selected) == 2198,
        "Unexpected held-out cohort size",
    )

    training = set(
        df.loc[df.strat_fold <= 8, "patient_id"]
    )

    require(
        not training.intersection(selected.patient_id),
        "Patient leakage",
    )

    selected["source_available"] = [
        all(
            (DATA / (name + suffix)).is_file()
            for suffix in (".hea", ".dat")
        )
        for name in selected.filename_hr
    ]

    return selected.sort_values("ecg_id")


def lock_protocol(selected):
    paths = [
        Path(__file__),
        Path(h5.__file__),
        Path(recovery.__file__),
        Path(ac.__file__),
        Path("preprocessing/tcg_tensor.py"),
    ]

    protocol = {
        "architecture": "U23",
        "fold": FOLD,
        "recordings": len(selected),
        "patients": int(selected.patient_id.nunique()),
        "available_hr": int(selected.source_available.sum()),
        "source_sha256": {
            str(p.resolve().relative_to(Path.cwd())): digest(p)
            for p in paths
        },
        "frozen_checkpoints_sha256": FROZEN,
        "cohort_sha256": hashlib.sha256(
            selected.to_csv(index=False).encode()
        ).hexdigest(),
        "policy": (
            "Preserve valid historical three-lead parameters; "
            "A2 for nine additional leads with base fallback; "
            "validated U8 direct recovery for historical failures."
        ),
        "diagnostic_targets_used": False,
        "model_training": False,
        "normalization_refitting": False,
    }

    path = OUT / "protocol.json"

    if path.exists():
        require(
            json.loads(path.read_text()) == protocol,
            "Locked extraction protocol changed",
        )
    else:
        write_json(path, protocol)
        selected.to_csv(OUT / "cohort.csv", index=False)

        write_json(
            OUT / "provenance.json",
            {
                "git_revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    text=True,
                ).strip(),
            },
        )

    print("PASS | Locked extraction protocol")


def control():
    """Verify extraction compatibility on a development recording."""

    path = OUT / "control.json"

    if path.exists():
        result = json.loads(path.read_text())

        require(
            digest(Path(result["archive"])) == result["archive_sha256"],
            "Saved control changed",
        )

        print("PASS | Existing extraction control")
        return

    metadata = pd.read_csv(
        DATA / "ptbxl_database.csv",
        usecols=["ecg_id", "strat_fold", "filename_hr"],
    )

    base = Path("results/hyp_twelve_lead_v1/tensors")

    for row in metadata[
        metadata.strat_fold <= 8
    ].sort_values("ecg_id").to_dict("records"):

        ecg_id = int(row["ecg_id"])
        old = base / f"tcg12_{ecg_id}.npz"

        if not old.exists():
            continue

        if not Path(f"tcg_tensor_{ecg_id}.npz").exists():
            continue

        try:
            validate(old, ecg_id)
        except ValueError:
            continue

        new = OUT / "controls" / old.name

        if not new.exists():
            historical(row, new)

        validate(new, ecg_id)

        with np.load(old, allow_pickle=False) as a:
            with np.load(new, allow_pickle=False) as b:

                np.testing.assert_array_equal(
                    a["qrs_samples"], b["qrs_samples"]
                )

                for lead in HISTORICAL:
                    j = LEADS.index(lead)

                    np.testing.assert_array_equal(
                        a["tensor"][j], b["tensor"][j]
                    )

                    np.testing.assert_array_equal(
                        a["baseline_mV"][j],
                        b["baseline_mV"][j],
                    )

                n = len(a["qrs_samples"])

                differences = []

                for j in range(12):
                    for k in range(n):

                        wa = ac.waveform(recovery.unpack(
                            a["tensor"][j, :, :, k],
                            a["baseline_mV"][j, k],
                        ))

                        wb = ac.waveform(recovery.unpack(
                            b["tensor"][j, :, :, k],
                            b["baseline_mV"][j, k],
                        ))

                        differences.append(
                            float(ac.rms(wa - wb))
                        )

                p95 = float(np.quantile(differences, .95))
                maximum = float(np.max(differences))

                require(
                    p95 <= 1 and maximum <= 10,
                    "Historical waveform equivalence failed",
                )

        write_json(path, {
            "ecg_id": ecg_id,
            "waveform_p95_uV": p95,
            "waveform_max_uV": maximum,
            "archive": str(new),
            "archive_sha256": digest(new),
        })

        print(
            "PASS | Development extraction control",
            "| ECG:", ecg_id,
            "| p95 waveform error:", p95,
            "| maximum:", maximum,
        )
        return

    raise RuntimeError("No compatible development control found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    require(1 <= args.workers <= 2, "Invalid worker count")

    print("=== H2-B | FROZEN HELD-OUT EXTRACTION ===")

    for name in (
        "tensors", "recovered", "controls", "receipts"
    ):
        (OUT / name).mkdir(parents=True, exist_ok=True)

    preflight()
    selected = cohort()
    lock_protocol(selected)
    control()

    records = selected.to_dict("records")
    completed = {}

    for row in records:
        ecg_id = int(row["ecg_id"])
        path = OUT / "receipts" / f"{ecg_id}.json"

        if not path.exists():
            continue

        report = json.loads(path.read_text())

        if report["status"] == "success":
            archive = Path(report["archive"])
            validate(archive, ecg_id)

            require(
                digest(archive) == report["archive_sha256"],
                f"Completed archive changed: {ecg_id}",
            )

        completed[ecg_id] = report

    pending = [
        row for row in records
        if int(row["ecg_id"]) not in completed
    ]

    print("Requested:", len(records))
    print("Previously completed:", len(completed))
    print("Pending:", len(pending))
    print("Workers:", args.workers)

    started = time.perf_counter()

    if pending:
        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:

            futures = [
                executor.submit(worker, row)
                for row in pending
            ]

            for k, future in enumerate(
                as_completed(futures), 1
            ):
                report = future.result()
                completed[report["ecg_id"]] = report

                if report["status"] != "success":
                    print(
                        "QC |", report["ecg_id"],
                        report["status"],
                        report.get("error", ""),
                        flush=True,
                    )

                if k % 25 == 0 or k == len(pending):
                    elapsed = time.perf_counter() - started
                    remaining = (len(pending) - k) * elapsed / k

                    successful = sum(
                        r["status"] == "success"
                        for r in completed.values()
                    )

                    print(
                        f"{len(completed)}/{len(records)}"
                        f" | successful={successful}"
                        f" | elapsed={elapsed/60:.2f} min"
                        f" | ETA={remaining/60:.2f} min",
                        flush=True,
                    )

    summary = pd.DataFrame(completed.values())
    summary = summary.sort_values("ecg_id")

    summary.to_csv(OUT / "extraction_quality.csv", index=False)

    successful = summary[summary.status == "success"]

    successful[
        [
            "ecg_id",
            "patient_id",
            "archive",
            "archive_sha256",
            "beats",
            "median_rmse_uV",
            "extraction_method",
        ]
    ].to_csv(
        OUT / "inference_cohort.csv",
        index=False,
    )

    print("\n=== EXTRACTION COVERAGE ===")
    print(summary.status.value_counts().to_string())

    print("\n=== EXTRACTION METHODS ===")
    print(
        successful.extraction_method
        .value_counts().to_string()
    )

    print("\n=== RECONSTRUCTION QUALITY ===")
    print(
        successful.groupby("extraction_method")[
            ["beats", "median_rmse_uV", "p95_rmse_uV"]
        ].median().to_string()
    )

    print("\nSuccessful ECGs:", len(successful))
    print("Successful patients:", successful.patient_id.nunique())
    print("Coverage:", len(successful) / len(selected))

    for name, expected in FROZEN.items():
        require(
            digest(BUNDLE / name) == expected,
            f"Frozen checkpoint changed: {name}",
        )

    print("PASS | Frozen model integrity")
    print("PASS | Patient-disjoint fold 10")
    print("PASS | Incremental extraction receipts")
    print("PASS | No diagnostic target evaluation")
    print("PASS | No model training")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
