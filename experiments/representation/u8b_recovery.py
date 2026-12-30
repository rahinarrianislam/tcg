"""Training-only direct extraction and historical compatibility pilot."""

import argparse
import json
import sys
import time
import traceback

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

U8A = ROOT / (
    "results/u8a_native_targets_v1/"
    "20261228_234455_074124"
)

DATA = ROOT / "ptb-xl/1.0.3"
OLD = ROOT / "results/hyp_twelve_lead_v1/tensors"
DOC = ROOT / "experiments/representation/protocols/U8B.md"

SEED = 20261229

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

HISTORICAL = ("II", "V1", "V5")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(p):
    return (
        p[:30].reshape(5, 3, 2)
        .transpose(0, 2, 1)
        .reshape(10, 3)
    )


def unpack(x, b):
    return np.r_[
        x.reshape(5, 2, 3)
        .transpose(0, 2, 1)
        .reshape(30),
        b,
    ]


def self_test():
    p = np.arange(31, dtype=float)

    np.testing.assert_array_equal(
        unpack(pack(p), p[30]), p
    )

    print("PASS | Optimizer/tensor coordinate round trip")


def select_plan():
    cohort = pd.read_csv(
        U8A / "targets/cohort.csv"
    )

    queue = pd.read_csv(
        U8A / "targets/recovery_queue.csv"
    )

    require(
        len(queue) == 373 and queue.ecg_id.is_unique,
        "Recovery queue changed",
    )

    require(
        cohort.ecg_id.is_unique,
        "Duplicate cohort identifiers",
    )

    expected = cohort.loc[
        (cohort.strat_fold <= 9)
        & ~cohort.tensor_present,
        "ecg_id",
    ]

    require(
        set(queue.ecg_id) == set(expected),
        "Recovery queue mismatch",
    )

    train = cohort[
        cohort.strat_fold <= 7
    ].copy().set_index("ecg_id")

    with np.load(
        U8A / "targets/train_targets.npz",
        allow_pickle=False,
    ) as z:

        ids = z["ecg_id"]

        require(
            len(ids) == len(train)
            and len(np.unique(ids)) == len(ids),
            "Training cohort mismatch",
        )

        train = train.loc[ids].reset_index()

        np.testing.assert_array_equal(
            train.patient_id, z["patient_id"]
        )

        np.testing.assert_array_equal(
            train.strat_fold, z["fold"]
        )

        np.testing.assert_array_equal(
            train.tensor_present, z["tensor_present"]
        )

        targets = z["target"] & z["eligible"]

        labels = {
            str(code): targets[:, j]
            for j, code in enumerate(z["codes"])
        }

    missing = ~train.tensor_present.to_numpy()
    cached = ~missing

    rng = np.random.default_rng(SEED)

    used = set()
    pieces = []

    def pick(mask, n, group, role, optional=False):
        pool = train.loc[
            mask & ~train.patient_id.isin(used).to_numpy()
        ]

        pool = pool.iloc[
            rng.permutation(len(pool))
        ].drop_duplicates("patient_id")

        if optional:
            n = min(n, len(pool))

        require(
            len(pool) >= n,
            f"Insufficient pilot candidates: {group}",
        )

        part = pool.iloc[:n].copy()

        part["group"] = group
        part["role"] = role

        used.update(part.patient_id)
        pieces.append(part)

    pick(
        missing & labels["PACE"],
        8, "PACE", "recovery",
    )

    for code in ("AFLT", "AFIB", "PSVT", "SVTAC"):
        pick(
            missing & ~labels["PACE"] & labels[code],
            1, code, "recovery", optional=True,
        )

    remaining = 16 - sum(len(p) for p in pieces)

    pick(
        missing & ~labels["PACE"],
        remaining, "other_missing", "recovery",
    )

    pick(
        cached & labels["AFIB"],
        2, "AFIB_control", "control",
    )

    pick(
        cached & labels["NORM"] & labels["SR"],
        2, "NORM_SR_control", "control",
    )

    plan = pd.concat(pieces, ignore_index=True)

    require(
        len(plan) == 20 and plan.patient_id.is_unique,
        "Pilot overlap",
    )

    require(
        set(plan[plan.role == "recovery"].ecg_id)
        <= set(queue.ecg_id),
        "Non-recovery record selected",
    )

    require(
        plan.strat_fold.between(1, 7).all(),
        "Nontraining record selected",
    )

    return plan[[
        "ecg_id", "patient_id", "strat_fold",
        "filename_hr", "role", "group",
    ]]


def source_files(plan):
    import wfdb

    paths = set()

    for row in plan.itertuples(index=False):
        base = (DATA / row.filename_hr).resolve()

        base.relative_to(DATA.resolve())

        header = wfdb.rdheader(str(base))

        paths.add(base.with_suffix(".hea"))

        for name in set(header.file_name):
            path = (base.parent / name).resolve()
            path.relative_to(DATA.resolve())
            paths.add(path)

    return sorted(paths)


def extract(task):
    row, directory = task
    directory = Path(directory)

    from wfdb import processing
    import wfdb

    from experiments.representation import hyp_twelve_lead as h5
    from experiments.optimization import extraction_compression as ac

    started = time.perf_counter()

    i = int(row["ecg_id"])

    report = dict(
        row, status="failed", error="", control_pass=False
    )

    try:
        require(
            tuple(h5.LEADS) == LEADS
            and tuple(h5.EXISTING) == HISTORICAL,
            "Historical lead configuration changed",
        )

        require(
            (ac.fit.FS, ac.fit.PRE, ac.fit.POST)
            == (360, 90, 198),
            "Historical window configuration changed",
        )

        header = wfdb.rdheader(
            str(DATA / row["filename_hr"])
        )

        names = [
            str(v).casefold() for v in header.sig_name
        ]

        require(
            len(names) == 12
            and len(set(names)) == 12
            and set(names) == {
                v.casefold() for v in LEADS
            },
            "Invalid lead set",
        )

        require(
            header.fs == 500
            and all(
                str(u).casefold() == "mv"
                for u in header.units
            ),
            "Unexpected sampling rate or voltage units",
        )

        # Preserve the original preprocessing and detector hierarchy.
        x = h5.read_record(row["filename_hr"])

        require(
            x.ndim == 2
            and x.shape[1] == 12
            and len(x) >= 288
            and np.isfinite(x).all(),
            "Invalid preprocessed ECG",
        )

        peaks = np.array([], dtype=np.int64)

        for lead in HISTORICAL:
            raw = np.asarray(
                processing.xqrs_detect(
                    sig=x[:, LEADS.index(lead)],
                    fs=360,
                    verbose=False,
                ),
                dtype=np.int64,
            )

            require(
                raw.ndim == 1
                and np.all(np.diff(raw) > 0)
                and (
                    (raw >= 0) & (raw < len(x))
                ).all(),
                "Invalid QRS sequence",
            )

            peaks = raw[
                (raw >= 90)
                & (raw + 198 <= len(x))
            ]

            if len(peaks):
                break

        report.update(
            detection_lead=lead,
            detected=len(raw),
            beats=len(peaks),
            boundary_excluded=len(raw)-len(peaks),
            over_old_cap=len(peaks)>33,
        )

        n = len(peaks)

        require(n > 0, "No complete QRS windows")

        report["median_anchor_interval_ms"] = (
            float(np.median(np.diff(peaks))*1000/360)
            if n > 1 else np.nan
        )

        tensor = np.empty((12, 10, 3, n))
        baseline = np.empty((12, n))
        rmse = np.empty((12, n))

        converged = np.zeros((12, n), dtype=bool)
        fallback = np.zeros_like(converged)

        predicted = np.empty((12, n, 288))

        for j, lead in enumerate(LEADS):
            mode = "base" if lead in HISTORICAL else "A2"

            for b, q in enumerate(peaks):
                report["fit_location"] = f"{lead}:{b}"

                report["completed_fits"] = int(
                    converged.sum()
                )

                beat = x[q-90:q+198, j]

                _, fit = ac.timed_fit(beat, mode)

                if mode == "A2" and not fit["converged"]:
                    fallback[j, b] = True
                    _, fit = ac.timed_fit(beat, "base")

                p = np.asarray(
                    fit["params"], dtype=float
                )

                require(
                    p.shape == (31,)
                    and np.isfinite(p).all(),
                    "Invalid fit parameters",
                )

                require(
                    bool(fit["converged"]),
                    "Nonconverged fit",
                )

                tensor[j, :, :, b] = pack(p)
                baseline[j, b] = p[30]

                reconstructed = ac.waveform(
                    unpack(
                        tensor[j, :, :, b],
                        baseline[j, b],
                    )
                )

                np.testing.assert_allclose(
                    reconstructed,
                    fit["fitted_mV"],
                    atol=1e-9,
                    rtol=1e-9,
                )

                np.testing.assert_allclose(
                    ac.rms(reconstructed-beat),
                    fit["rmse_mV"]*1000,
                    atol=.01,
                    rtol=1e-5,
                )

                rmse[j, b] = fit["rmse_mV"]
                converged[j, b] = True
                predicted[j, b] = reconstructed

        require(
            np.isfinite(tensor).all()
            and (tensor[:, :, 2, :] > 0).all()
            and np.isfinite(rmse).all()
            and (rmse >= 0).all(),
            "Invalid archive",
        )

        report.update(
            fits=12*n,
            completed_fits=12*n,
            fallbacks=int(fallback.sum()),
            median_rmse_uV=float(np.median(rmse)*1000),
            p95_rmse_uV=float(np.quantile(rmse, .95)*1000),
            max_rmse_uV=float(rmse.max()*1000),
        )

        # Compare newly fitted controls with their frozen archives.
        if row["role"] == "control":
            with np.load(
                OLD / f"tcg12_{i}.npz",
                allow_pickle=False,
            ) as z:

                require(
                    int(z["ecg_id"].item()) == i
                    and z["converged"].all(),
                    "Invalid historical control",
                )

                require(
                    int(z["sampling_hz"].item()) == 360,
                    "Control sampling mismatch",
                )

                old_names = [
                    str(v).casefold() for v in z["leads"]
                ]

                order = [
                    old_names.index(v.casefold())
                    for v in LEADS
                ]

                old_peaks = z["qrs_samples"]

                report["anchor_match"] = bool(
                    np.array_equal(peaks, old_peaks)
                )

                if report["anchor_match"]:
                    old_t = z["tensor"][order]
                    old_b = z["baseline_mV"][order]
                    old_rmse = z["rmse_mV"][order]

                    require(
                        old_t.shape == tensor.shape
                        and old_b.shape == baseline.shape,
                        "Historical dimension mismatch",
                    )

                    original = np.stack([
                        ac.waveform(
                            unpack(
                                old_t[j, :, :, b],
                                old_b[j, b],
                            )
                        )
                        for j in range(12)
                        for b in range(n)
                    ]).reshape(12, n, 288)

                    beats = np.stack([
                        x[q-90:q+198].T for q in peaks
                    ], axis=1)

                    np.testing.assert_allclose(
                        ac.rms(original-beats),
                        old_rmse*1000,
                        atol=.01,
                        rtol=1e-5,
                    )

                    d = ac.rms(original-predicted)

                    report.update(
                        control_wave_p95_uV=float(
                            np.quantile(d, .95)
                        ),
                        control_wave_max_uV=float(d.max()),
                        control_rmse_median_delta_uV=float(
                            np.median(abs(old_rmse-rmse))*1000
                        ),
                    )

                    report["control_pass"] = bool(
                        np.quantile(d, .95) <= 1
                        and d.max() <= 10
                        and report[
                            "control_rmse_median_delta_uV"
                        ] <= .1
                    )

        folder = directory / (
            "recovered"
            if row["role"] == "recovery"
            else "controls"
        )

        path = folder / f"tcg12_{i}.npz"

        require(
            not path.exists(), "Output already exists"
        )

        temp = path.with_suffix(".tmp.npz")

        np.savez_compressed(
            temp,
            ecg_id=i,
            tensor=tensor,
            baseline_mV=baseline,
            rmse_mV=rmse,
            converged=converged,
            fallback=fallback,
            qrs_samples=peaks,
            leads=np.asarray(LEADS),
            sampling_hz=360,
            detection_lead=report["detection_lead"],
            components=np.asarray([
                "P+", "P-", "Q+", "Q-", "R+",
                "R-", "S+", "S-", "T+", "T-",
            ]),
            fields=np.asarray([
                "weight_mV",
                "midpoint_ms",
                "spread_ms",
            ]),
            extraction_method="U8_direct_historical_base3_A2_9",
        )

        with np.load(temp, allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["tensor"], tensor
            )

            np.testing.assert_array_equal(
                z["qrs_samples"], peaks
            )

        temp.replace(path)

        report["status"] = "success"

    except Exception as exc:
        report.update(
            error=repr(exc),
            traceback=traceback.format_exc(),
        )

    report["seconds"] = time.perf_counter()-started

    return report


def evaluate(out, plan_path, workers):
    from experiments.representation.u8a_native_targets import snapshot
    from experiments.optimization import extraction_compression as ac

    self_test()

    before = pd.read_csv(
        U8A / "tensor_inventory.csv"
    )

    pd.testing.assert_frame_equal(
        before, snapshot()
    )

    ac.verify_mathematics()

    plan = pd.read_csv(plan_path)

    pd.testing.assert_frame_equal(
        plan, select_plan()
    )

    out.mkdir(parents=True, exist_ok=False)

    (out / "recovered").mkdir()
    (out / "controls").mkdir()

    tasks = [
        (r, str(out))
        for r in plan.to_dict("records")
    ]

    reports = []

    with ProcessPoolExecutor(
        max_workers=workers
    ) as pool:

        for k, report in enumerate(
            pool.map(extract, tasks), 1
        ):
            reports.append(report)

            pd.DataFrame(reports).to_csv(
                out / "progress.csv", index=False
            )

            print(
                f"{k}/{len(tasks)} | "
                f"{report['group']} | "
                f"{report['ecg_id']} | "
                f"{report['status']} | "
                f"{report.get('beats', 0)} beats | "
                f"{report['seconds']:.1f}s | "
                f"{report['error']}",
                flush=True,
            )

    result = pd.DataFrame(reports)

    result.to_csv(
        out / "pilot_results.csv", index=False
    )

    require(
        len(result) == len(plan)
        and set(result.ecg_id) == set(plan.ecg_id),
        "Incomplete pilot",
    )

    control = result[result.role == "control"]
    recover = result[result.role == "recovery"]

    gate = bool(
        len(control) == 4
        and control.status.eq("success").all()
        and control.control_pass.all()
    )

    count = int(recover.status.eq("success").sum())

    (out / "gate.json").write_text(
        json.dumps({
            "historical_compatibility": gate,
            "recovered": count,
            "attempted": len(recover),
            "advancement": (
                "Review failures and detector behavior "
                "before full run"
            ),
        }, indent=2) + "\n"
    )

    print("=== PILOT SUMMARY ===")

    print(
        result.groupby([
            "role", "group", "status"
        ]).size().to_string()
    )

    columns = [
        "ecg_id",
        "status",
        "control_pass",
        "anchor_match",
        "control_wave_p95_uV",
        "control_wave_max_uV",
        "control_rmse_median_delta_uV",
    ]

    print("=== HISTORICAL CONTROL REPRODUCTION ===")

    print(
        control.reindex(columns=columns)
        .to_string(index=False)
    )

    print("Recovery success:", count, "/", len(recover))
    print("Historical compatibility gate:", gate)

    pd.testing.assert_frame_equal(
        before, snapshot()
    )

    print("PASS | Original tensor inventory unchanged")
    print("PASS | No fold 8–10 extraction")
    print("DONE |", out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers", type=int, default=2
    )

    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", type=Path)

    parser.add_argument(
        "--self-test", action="store_true"
    )

    args = parser.parse_args()

    require(
        1 <= args.workers <= 4,
        "Use 1–4 processes",
    )

    if args.self_test:
        self_test()
        return

    if args.out is not None:
        evaluate(args.out, args.plan, args.workers)
        return

    from reproducibility.provenance import run

    base = (
        ROOT / "results/u8b_recovery_pilot_v1"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    base.mkdir(parents=True, exist_ok=False)

    plan = select_plan()
    path = base / "plan.csv"

    plan.to_csv(path, index=False)

    print("=== LOCKED PILOT ===")

    print(
        plan.groupby(["role", "group"])
        .size().to_string()
    )

    inputs = [
        path,
        DOC,
        U8A / "tensor_inventory.csv",
        U8A / "targets/cohort.csv",
        U8A / "targets/recovery_queue.csv",
        U8A / "targets/train_targets.npz",
    ]

    inputs += source_files(plan)

    inputs += [
        OLD / f"tcg12_{i}.npz"
        for i in plan.loc[
            plan.role.eq("control"), "ecg_id"
        ]
    ]

    out = base / "pilot"

    status = run(
        ROOT,
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "experiments.representation.u8b_recovery",
            "--out",
            str(out),
            "--plan",
            str(path),
            "--workers",
            str(args.workers),
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=ROOT / "results/_provenance/u8b",
        seeds=[SEED],
    )

    require(
        status["status"] == "completed",
        status["status"],
    )

    print("RUN:", base.relative_to(ROOT))


if __name__ == "__main__":
    main()
