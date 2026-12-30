"""H3/H4 — Tensor-derived morphology and voltage investigation."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import sys
import subprocess
import time
import fcntl
import hashlib
import json

from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import scipy
import sklearn

from scipy.special import ndtr

from experiments.commercial_benchmarks import matched_multilabel as m
from experiments.commercial_benchmarks import train_tensor_lgbm as tt
from preprocessing import fit


ROOT = Path("results/hyp_tensor_voltage_v1")

M1 = Path(
    'results/matched_diagnostic_benchmark'
)

H2 = Path(
    'results/hypertrophy_morphology'
)

SEEDS = (42, 43, 44, 45, 46)

H = m.CLASSES.index("HYP")

T = (np.arange(288) - 90) * 1000 / 360

LEADS = ("II", "V1", "V5")

DRAWS = 10000

m.PARAMETERS["n_jobs"] = 1

check = m.require
eq = np.testing.assert_array_equal


def window(a, b):
    return (T >= a) & (T < b)


def decode(i, verify=False):
    # Reconstruct exclusively from fitted tensor parameters.
    with np.load(
        f"tcg_tensor_{i}.npz",
        allow_pickle=False,
    ) as z:
        eq(z["leads"], LEADS)

        eq(
            z["components"],
            (
                "P+", "P-",
                "Q+", "Q-",
                "R+", "R-",
                "S+", "S-",
                "T+", "T-",
            ),
        )

        eq(
            z["fields"],
            ("weight_mV", "midpoint_ms", "spread_ms"),
        )

        eq(z["ecg_id"].item(), i)
        eq(z["sampling_hz"].item(), 360)

        b = z["baseline_mV"]
        a = z["tensor"]
        peaks = z["qrs_samples"]

        check(
            z["converged"].all(),
            f"Nonconvergence in {i}",
        )

    check(
        a.shape == (3, 10, 3, len(peaks))
        and b.shape == (3, len(peaks))
        and len(peaks) > 0
        and np.all(np.diff(peaks) > 0),
        f"Invalid archive {i}",
    )

    check(
        np.isfinite(a).all()
        and np.isfinite(b).all()
        and (a[:, :, 2] > 0).all(),
        f"Invalid parameters {i}",
    )

    k, mid, s = a.transpose(2, 0, 3, 1)

    u = (
        T - mid[..., None]
    ) / s[..., None]

    # T-wave components use complementary Gaussian CDFs.
    u[:, :, 8:] *= -1

    signs = np.array([
        1, -1,
        -1, 1,
        1, -1,
        -1, 1,
        1, -1,
    ])

    x = (
        ndtr(u) * (k * signs)[..., None]
    ).sum(axis=2) + b[..., None]

    # Verify vectorized decoding against the original fitter.
    if verify:
        for j in range(3):
            p = (
                a[j, :, :, 0]
                .reshape(5, 2, 3)
                .transpose(0, 2, 1)
                .ravel()
            )

            np.testing.assert_allclose(
                x[j, 0],
                fit.model_12cdf(
                    T,
                    np.r_[p, b[j, 0], 0.0, 0.0],
                ),
                atol=1e-9,
                rtol=1e-9,
            )

    return x


def features(x):
    # Fixed windows serve as morphological proxies.
    x = x - np.median(
        x[:, :, window(-85, -65)],
        axis=-1,
        keepdims=True,
    )

    med = np.median(x, axis=1)

    morph = {}
    volt = {}

    # H3 — 84 reconstructed morphology features.
    for j, lead in enumerate(LEADS):
        for tag, a, b in (
            ("p", -220, -85),
            ("qrs", -60, 80),
            ("st", 80, 130),
            ("late", 130, 350),
        ):
            v = med[j, window(a, b)]

            for name, value in zip(
                (
                    "max",
                    "min",
                    "range",
                    "mean",
                    "absmean",
                    "sd",
                    "roughness",
                ),
                (
                    v.max(),
                    v.min(),
                    np.ptp(v),
                    v.mean(),
                    np.abs(v).mean(),
                    v.std(),
                    np.abs(np.diff(v)).mean(),
                ),
            ):
                morph[f"{lead}_{tag}_{name}"] = value

    # H4 — beat-level voltage and morphology summaries.
    q = x[:, :, window(-60, 80)]

    hi = np.maximum(q.max(axis=-1), 0)
    lo = np.maximum(-q.min(axis=-1), 0)

    span = np.ptp(q, axis=-1)

    mag = np.abs(q)
    peak = mag.max(axis=-1)

    ms = 1000 / 360

    def add(name, v):
        volt[name + "_median"] = np.median(v)

        volt[name + "_iqr"] = (
            np.percentile(v, 75)
            - np.percentile(v, 25)
        )

    for j, lead in enumerate(LEADS):
        for key, v in {
            "pos_mV": hi[j],
            "neg_mV": lo[j],
            "span_mV": span[j],

            "signed_area_mVms": (
                q[j].sum(axis=-1) * ms
            ),

            "abs_area_mVms": (
                mag[j].sum(axis=-1) * ms
            ),

            "half_peak_occupancy_ms": (
                (
                    mag[j]
                    > 0.5 * peak[j, :, None]
                ).sum(axis=-1) * ms
            ),

            "equiv_width_ms": (
                mag[j].sum(axis=-1)
                * ms
                / np.maximum(peak[j], 0.01)
            ),

            "slope_mVms": (
                np.abs(
                    np.diff(q[j], axis=-1)
                ).max(axis=-1) / ms
            ),

            "st_mV": (
                x[j][:, window(80, 130)]
                .mean(axis=-1)
            ),

            "late_area_mVms": (
                x[j][:, window(130, 350)]
                .sum(axis=-1) * ms
            ),

            "p_span_mV": np.ptp(
                x[j][:, window(-220, -85)],
                axis=-1,
            ),
        }.items():
            add(lead + "_" + key, v)

    # Cross-lead voltage relationships.
    for key, v in {
        "V1_neg_plus_V5_pos": (
            lo[1] + hi[2]
        ),

        "V5_minus_V1_pos": (
            hi[2] - hi[1]
        ),

        "V1_minus_V5_neg": (
            lo[1] - lo[2]
        ),

        "V5_to_V1_log_span": np.log(
            (span[2] + 0.01)
            / (span[1] + 0.01)
        ),

        "three_lead_norm": np.linalg.norm(
            span,
            axis=0,
        ),

        "V5_minus_II_span": (
            span[2] - span[0]
        ),
    }.items():
        add(key, v)

    return morph, volt


def matrices(cohort):
    a = []
    b = []

    for j, i in enumerate(cohort.ecg_id, 1):
        row = features(
            decode(
                int(i),
                verify=(j == 1 or j % 1000 == 0),
            )
        )

        a.append(list(row[0].values()))
        b.append(list(row[1].values()))

        if j % 500 == 0 or j == len(cohort):
            print(
                f"Decoded {j}/{len(cohort)}",
                flush=True,
            )

    mo = np.asarray(a)
    vo = np.asarray(b)

    check(
        np.isfinite(mo).all()
        and np.isfinite(vo).all(),
        "Nonfinite features",
    )

    check(
        mo.shape[1] == 84
        and vo.shape[1] == 78,
        "Feature count mismatch",
    )

    # Reproduce the existing 371-feature hybrid baseline.
    base = m.wa.prepare(cohort)["all_hybrid"]

    expected = pd.read_csv(
        M1 / "feature_details.csv"
    ).set_index("model")

    check(
        m.digest_array(base)
        == expected.loc[
            "TCG_ALL_HYBRID",
            "matrix_hash",
        ],
        "Original TCG feature matrix differs from M1",
    )

    print("\n=== FEATURE VERIFICATION ===")
    print(f"Hybrid baseline: {base.shape}")
    print(f"H3 morphology: {mo.shape}")
    print(f"H4 voltage: {vo.shape}")
    print("PASS | Existing M1 matrix reproduced")

    return (
        base,
        mo,
        vo,
        [list(d) for d in row],
    )


def reference(
    path,
    cohort,
    val,
    y,
    ok,
    expected=None,
):
    with np.load(
        path,
        allow_pickle=False,
    ) as z:
        ids = z["ecg_id"]

        check(
            np.unique(ids).size == len(ids),
            "Duplicate comparator IDs",
        )

        idx = pd.Index(ids).get_indexer(
            cohort.ecg_id.to_numpy()[val][ok]
        )

        check(
            (idx >= 0).all(),
            f"Missing validation IDs in {path}",
        )

        eq(
            z["patient_id"][idx],
            cohort.patient_id.to_numpy()[val][ok],
        )

        t = z["actual"][idx]
        p = z["probabilities"][idx]

        if p.ndim == 2 and p.shape[1] == 5:
            eq(z["classes"], m.CLASSES)

            eq(
                z["eligible"][idx, H],
                np.ones(len(idx), bool),
            )

            t = t[:, H]
            p = p[:, H]

        eq(t.reshape(-1), y)

        p = p.reshape(-1)

        m.ml.check_scores(p, len(y))

        if expected is not None:
            stats = m.ml.binary_metrics(y, p)

            np.testing.assert_allclose(
                [
                    stats["AUROC"],
                    stats["AP"],
                    stats["F1"],
                ],
                expected,
                atol=1e-6,
                rtol=0,
            )

        return p


def bootstrap(
    y,
    patients,
    scores,
    comparisons,
    out,
):
    group, people = pd.factorize(patients)

    n = len(people)

    plans = {
        k: m.ranking_plan(
            y,
            p,
            np.ones(len(y), bool),
        )
        for k, p in scores.items()
    }

    def calc(w):
        return np.stack(
            [
                m.weighted_scores(w, plan)
                for plan in plans.values()
            ],
            axis=1,
        )

    baseline = calc(
        np.ones((1, len(y)))
    )[0]

    metrics = ("AUROC", "AP", "F1")

    names = list(scores)

    # Verify optimized bootstrap computations.
    for j, p in enumerate(scores.values()):
        stats = m.ml.binary_metrics(y, p)

        np.testing.assert_allclose(
            baseline[j],
            [stats[k] for k in metrics],
            atol=1e-10,
        )

    print("\nPASS | Bootstrap verified against sklearn")
    print(f"Patients: {n:,}")

    rng = np.random.default_rng(42)

    draws = np.empty(
        (DRAWS, len(scores), 3)
    )

    for start in range(0, DRAWS, 32):
        count = min(32, DRAWS - start)

        # Retain every ECG belonging to a sampled patient.
        weights = rng.multinomial(
            n,
            np.full(n, 1 / n),
            size=count,
        )

        draws[start:start + count] = calc(
            weights[:, group].astype(float)
        )

        if start % 1600 == 0:
            print(
                f"Bootstrap {start + count}/{DRAWS}",
                flush=True,
            )

    rows = []

    # Bonferroni correction across contrasts and metrics.
    size = len(comparisons) * len(metrics)

    tail = 0.025 / size

    for first, second in comparisons:
        a = names.index(first)
        b = names.index(second)

        for k, metric in enumerate(metrics):
            delta = (
                draws[:, a, k]
                - draws[:, b, k]
            )

            lo, hi, al, ah = np.quantile(
                delta,
                [
                    0.025,
                    0.975,
                    tail,
                    1 - tail,
                ],
            )

            rows.append({
                "candidate": first,
                "reference": second,
                "metric": metric,
                "difference": (
                    baseline[a, k]
                    - baseline[b, k]
                ),
                "lower_95": lo,
                "upper_95": hi,
                "family_size": size,
                "adjusted_lower": al,
                "adjusted_upper": ah,
                "adjusted_excludes_zero": bool(
                    al > 0 or ah < 0
                ),
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        out / "paired_comparisons.csv",
        index=False,
    )

    print("\n=== PAIRED PATIENT BOOTSTRAP ===")
    print(df.round(6).to_string(index=False))


def main():
    started = monotonic()

    print(
        "=== H3/H4 TENSOR-DERIVED "
        "MORPHOLOGY AND VOLTAGE ==="
    )

    print("Fold 10 excluded.")
    print("Planned fits: 30")
    print(f"Seeds: {SEEDS}")
    print(f"Bootstrap draws: {DRAWS}")

    cohort, folds = m.ml.load_cohort()

    target, eligible = m.ml.load_targets(
        cohort,
        folds,
    )

    m.verify_cohort(
        cohort,
        folds,
        target,
        eligible,
    )

    check(
        m.THRESHOLD == m.ml.THRESHOLD == 0.5,
        "Expected fixed threshold 0.5",
    )

    val = folds == 9
    ok = eligible[val, H].astype(bool)

    y = target[val, H][ok]

    patients = (
        cohort.patient_id.to_numpy()[val][ok]
    )

    check(
        len(y) == 2145
        and y.sum() == 268
        and len(np.unique(patients)) == 1916,
        "Unexpected HYP cohort",
    )

    cfg = {
        "seeds": SEEDS,
        "params": m.PARAMETERS,
        "draws": DRAWS,
        "threshold": 0.5,

        "versions": [
            m.lgb.__version__,
            np.__version__,
            pd.__version__,
            scipy.__version__,
            sklearn.__version__,
        ],

        "code": {
            str(p): m.digest_file(p)
            for p in (
                __file__,
                fit.__file__,
                m.__file__,
                m.wa.__file__,
                m.ml.__file__,
                tt.__file__,
            )
        },

        "data": [
            m.digest_array(x)
            for x in (
                cohort[
                    ["ecg_id", "patient_id"]
                ].to_numpy(),
                folds,
                target,
                eligible,
            )
        ],
    }

    # Load existing commercial and TCG predictions.
    refs = {}

    for label, name in (
        ("A_hybrid", "TCG_ALL_HYBRID"),
        ("GE3", "GE_12SL_3lead"),
        ("Glasgow3", "Glasgow_3lead"),
    ):
        refs[label] = reference(
            M1 / f"{name}_ensemble.npz",
            cohort,
            val,
            y,
            ok,
        )

        print(f"PASS | {label} comparator aligned")

    h2 = H2 / "I_hybrid_all.npz"

    if h2.exists():
        refs["H2_all"] = reference(
            h2,
            cohort,
            val,
            y,
            ok,
            [0.904609, 0.665477, 0.545455],
        )

        print(
            "PASS | H2 all-feature comparator aligned"
        )

    else:
        print(
            "WARNING | H2 I_hybrid_all.npz absent. "
            "H2 comparison omitted."
        )

    cfg["references"] = {
        k: m.digest_array(v)
        for k, v in refs.items()
    }

    print("\nChecking tensor inventory...")

    archive = hashlib.sha256()

    for j, i in enumerate(cohort.ecg_id, 1):
        archive.update(
            m.digest_file(
                f"tcg_tensor_{int(i)}.npz"
            ).encode()
        )

        if j % 5000 == 0:
            print(
                f"Verified {j}/{len(cohort)} archives",
                flush=True,
            )

    cfg["archive"] = archive.hexdigest()

    fingerprint = hashlib.sha256(
        json.dumps(
            cfg,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    out = output_directory('hypertrophy_voltage', fingerprint)

    out.mkdir(exist_ok=True)

    print(f"Output: {out}")

    if (out / "DONE.txt").exists():
        print(f"DONE | {out}")
        return

    (out / "configuration.json").write_text(
        json.dumps(cfg, indent=2)
    )

    cache = out / "features.npz"

    if not cache.exists():
        base, mo, vo, columns = matrices(cohort)

        (out / "feature_names.json").write_text(
            json.dumps(columns, indent=2)
        )

        m.atomic_npz(
            cache,
            ecg_id=cohort.ecg_id.to_numpy(),
            base=base,
            morph=mo,
            voltage=vo,
        )

    else:
        with np.load(
            cache,
            allow_pickle=False,
        ) as z:
            eq(
                z["ecg_id"],
                cohort.ecg_id.to_numpy(),
            )

            base = z["base"]
            mo = z["morph"]
            vo = z["voltage"]

        print("REUSED | Feature cache")

    designs = {
        "A_hybrid": (base,),
        "H3_morph": (mo,),
        "H4_voltage": (vo,),
        "H3_aug": (base, mo),
        "H4_aug": (base, vo),
        "H34_combined": (base, mo, vo),
    }

    scores = {}
    individual = []

    for name, blocks in designs.items():
        x = np.column_stack(blocks)

        digest = m.digest_array(x)

        folder = out / name
        folder.mkdir(exist_ok=True)

        predictions = []

        print(f"\n=== {name} ===")
        print(f"Features: {x.shape}")

        for seed in SEEDS:
            p, best, used, reused = m.checkpoint(
                folder,
                name,
                x,
                digest,
                cohort,
                folds,
                target,
                eligible,
                H,
                seed,
            )

            predictions.append(p)

            individual.append({
                "model": name,
                "seed": seed,
                "best_iteration": best,
                "features": used,
                **m.ml.binary_metrics(y, p[ok]),
            })

            action = (
                "REUSED" if reused else "SAVED"
            )

            print(
                f"{action} {len(individual)}/30 | "
                f"{name} | seed {seed}",
                flush=True,
            )

        p = np.mean(predictions, axis=0)

        scores[name] = p[ok]

        stats = m.ml.binary_metrics(y, p[ok])

        print(
            f"AUROC={stats['AUROC']:.6f} | "
            f"AP={stats['AP']:.6f} | "
            f"F1={stats['F1']:.6f} | "
            f"Recall={stats['recall']:.6f}"
        )

        m.atomic_npz(
            out / f"{name}.npz",
            ecg_id=cohort.ecg_id.to_numpy()[val],
            patient_id=cohort.patient_id.to_numpy()[val],
            actual=target[val, H],
            eligible=ok,
            probabilities=p,
            seed_probabilities=np.stack(predictions),
            seeds=np.array(SEEDS),
        )

        if name == "A_hybrid":
            deviation = np.max(
                np.abs(scores[name] - refs[name])
            )

            print(
                "M1 baseline max prediction difference: "
                f"{deviation:.9g}"
            )

            if deviation > 1e-8:
                print(
                    "WARNING | Same-run baseline used. "
                    "M1 predictions differ."
                )

                scores["M1_hybrid"] = refs[name]

        del x

    scores.update({
        k: v
        for k, v in refs.items()
        if k != "A_hybrid"
    })

    seed_frame = pd.DataFrame(individual)

    seed_frame.to_csv(
        out / "seed_metrics.csv",
        index=False,
    )

    results = pd.DataFrame({
        k: m.ml.binary_metrics(y, v)
        for k, v in scores.items()
    }).T

    results.to_csv(
        out / "overall_results.csv",
        index_label="model",
    )

    print("\n=== HYP RESULTS AT 0.5 ===")

    print(
        results.sort_values(
            "AUROC",
            ascending=False,
        ).round(6).to_string()
    )

    print("\n=== SEED STABILITY ===")

    stability = seed_frame.groupby("model")[
        ["AUROC", "AP", "F1", "recall", "precision"]
    ].agg(["mean", "std"])

    stability.to_csv(
        out / "seed_summary.csv"
    )

    print(stability.round(6).to_string())

    comparisons = [
        ("H34_combined", k)
        for k in (
            "A_hybrid",
            "H3_aug",
            "H4_aug",
            "GE3",
            "Glasgow3",
        )
    ]

    comparisons.extend([
        ("H3_aug", "A_hybrid"),
        ("H4_aug", "A_hybrid"),
    ])

    if "H2_all" in scores:
        comparisons.append(
            ("H34_combined", "H2_all")
        )

    bootstrap(
        y,
        patients,
        scores,
        comparisons,
        out,
    )

    elapsed = (monotonic() - started) / 60

    (out / "DONE.txt").write_text(
        f"30 fits, {DRAWS} draws, "
        f"{elapsed:.2f} minutes\n"
    )

    print(f"\nElapsed: {elapsed:.2f} minutes")
    print(f"DONE | {out}")


def launch():
    log = (
        Path.home()
        / "tcg-runs"
        / "hyp_tensor_voltage.log"
    )

    log.parent.mkdir(
        exist_ok=True,
        parents=True,
    )

    for source in (
        M1 / "feature_details.csv",
        M1 / "GE_12SL_3lead_ensemble.npz",
        M1 / "Glasgow_3lead_ensemble.npz",
        M1 / "TCG_ALL_HYBRID_ensemble.npz",
    ):
        check(
            source.is_file(),
            f"Missing {source}",
        )

    with log.open("a") as stream:
        proc = subprocess.Popen(
            [
                "caffeinate",
                "-i",
                sys.executable,
                "-B",
                "-u",
                "-m",
                "experiments.representation.hyp_tensor_voltage",
                "--worker",
            ],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    print(f"Detached PID: {proc.pid}")
    print(f"Log: {log}")

    time.sleep(4)

    print("\n=== INITIAL PROGRESS ===")

    print(
        "\n".join(
            log.read_text(
                errors="replace"
            ).splitlines()[-12:]
        )
    )

    if proc.poll() not in (None, 0):
        raise SystemExit(
            "Launch failed. Check the log above."
        )


def worker():
    ROOT.mkdir(
        exist_ok=True,
        parents=True,
    )

    with (ROOT / ".lock").open("a") as lock:
        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError:
            print("H3/H4 already running or queued.")
            return

        print("H3/H4 queue started", time.ctime())

        modules = (
            "commercial.matched_thresholds",
            "representation.tcg12_pilot",
            "representation.hyp_morphology",
            "wearable.physiological_artifacts",
        )

        previous = None

        while True:
            status = subprocess.check_output(
                [
                    "ps",
                    "-axww",
                    "-o",
                    "command=",
                ],
                text=True,
            )

            active = [
                mod
                for mod in modules
                if "-m experiments." + mod in status
            ]

            queue = (
                Path.home()
                / "tcg-runs"
                / "wearable_w2_queue.lock"
            )

            if queue.exists():
                with queue.open("r") as f:
                    try:
                        fcntl.flock(
                            f,
                            fcntl.LOCK_SH
                            | fcntl.LOCK_NB,
                        )

                    except BlockingIOError:
                        active.append("W2 queue")

            if not active:
                break

            if active != previous:
                print(
                    "Waiting for",
                    ", ".join(active),
                    flush=True,
                )

                previous = active

            time.sleep(30)

        main()


if __name__ == "__main__":
    if sys.argv[1:] == ["--queue"]:
        launch()

    elif sys.argv[1:] in ([], ["--worker"]):
        worker()

    else:
        raise SystemExit(
            "Use --queue or no arguments."
        )