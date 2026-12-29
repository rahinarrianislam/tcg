"""Distributed analytical ambiguity stress test."""

from experiments.explainability import x4_ambiguity as x

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path("results/x4_distributed_v1")

REFERENCE = Path(
    'results/explanation_ambiguity'
)

LEVELS = (
    ("local", None),
    ("10pct", .10),
    ("25pct", .25),
    ("50pct", .50),
    ("100pct", 1.00),
)

DRAWS = 10000
SEED = 271227


def prepare(raw, baseline, witnesses, selected):
    rng = np.random.default_rng(
        SEED + int(selected.ecg_id)
    )

    # Retain the original X4-A witness as the first perturbation.
    match = (
        (witnesses.lead == selected.lead)
        & (witnesses.beat_index == selected.beat_index)
        & (witnesses.pair == selected.pair)
    )

    first = witnesses.loc[match].iloc[[0]]

    remaining = witnesses.loc[
        ~(
            (witnesses.lead == selected.lead)
            & (
                witnesses.beat_index
                == selected.beat_index
            )
        )
    ]

    remaining = (
        remaining.sample(
            frac=1,
            random_state=SEED + int(selected.ecg_id),
        )
        .drop_duplicates(["lead", "beat_index"])
    )

    ordered = pd.concat(
        [first, remaining],
        ignore_index=True,
    )

    changes = []

    for w in ordered.itertuples(index=False):
        equivalent, control, rms, crms = x.perturb(
            raw, baseline, w
        )

        lead = x.LEADS.index(w.lead)
        beat = int(w.beat_index)

        changes.append((
            lead,
            beat,
            equivalent[lead, beat].copy(),
            control[lead, beat].copy(),
            rms,
            crms,
        ))

    x.require(
        len(changes) > 0,
        "No valid perturbations",
    )

    return changes


def construct(raw, changes, count, arm):
    candidate = raw.copy()
    errors = []

    for lead, beat, equivalent, control, rms, crms in (
        changes[:count]
    ):
        if arm == "equivalent":
            candidate[lead, beat] = equivalent
            errors.append(rms)
        else:
            candidate[lead, beat] = control
            errors.append(crms)

    # Unmodified lead-beats contribute zero reconstruction drift.
    global_rms = np.sqrt(
        np.sum(np.square(errors))
        / (raw.shape[0] * raw.shape[1])
    )

    return candidate, float(global_rms)


def summarize(df, output):
    metrics = [
        "probability_drift",
        "attention_tv",
        "feature_rmse",
        "affected_feature_rmse",
        "global_waveform_rmse_uV",
    ]

    summary = (
        df.groupby(["arm", "level", "class"])[metrics]
        .agg([
            "median",
            lambda v: v.quantile(.95),
            "max",
        ])
    )

    summary.columns = [
        f"{metric}_{stat.replace('<lambda_0>', 'p95')}"
        for metric, stat in summary.columns
    ]

    summary.to_csv(output / "class_summary.csv")

    compact = (
        df.groupby(["arm", "level"])
        .agg(
            patients=("patient_id", "nunique"),
            median_coverage=("coverage", "median"),
            median_probability_drift=(
                "probability_drift", "median"
            ),
            p95_probability_drift=(
                "probability_drift",
                lambda v: v.quantile(.95),
            ),
            max_probability_drift=(
                "probability_drift", "max"
            ),
            median_attention_tv=(
                "attention_tv", "median"
            ),
            median_feature_rmse=(
                "feature_rmse", "median"
            ),
            median_waveform_rmse_uV=(
                "global_waveform_rmse_uV", "median"
            ),
        )
    )

    compact.to_csv(output / "overall_summary.csv")

    print("\n=== DISTRIBUTED STRESS TEST ===")
    print(compact.to_string())

    rng = np.random.default_rng(SEED)
    statistics = []

    # Ten contrasts: five classes and two metrics.
    for name in x.CLASSES:
        group = df[
            (df["class"] == name)
            & (df.arm == "equivalent")
        ]

        for metric in (
            "probability_drift",
            "attention_tv",
        ):
            paired = group.pivot(
                index="patient_id",
                columns="level",
                values=metric,
            )

            delta = (
                paired["100pct"] - paired["local"]
            ).to_numpy()

            indices = rng.integers(
                0, len(delta),
                size=(DRAWS, len(delta)),
            )

            draws = np.median(
                delta[indices], axis=1
            )

            statistics.append({
                "class": name,
                "metric": metric,
                "patients": len(delta),
                "median_maximum_minus_local":
                    np.median(delta),
                "adjusted_lower":
                    np.quantile(draws, .0025),
                "adjusted_upper":
                    np.quantile(draws, .9975),
            })

    stats = pd.DataFrame(statistics)

    x.save_csv(
        stats,
        output / "paired_bootstrap.csv",
    )

    print("\n=== PAIRED COVERAGE EFFECT ===")
    print(stats.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke",
        action="store_true",
    )
    args = parser.parse_args()

    start = perf_counter()

    selected = pd.read_csv(
        REFERENCE / "selected_witnesses.csv"
    )

    if args.smoke:
        selected = selected.head(2)

    witnesses = pd.read_csv(
        x.SOURCE / "witnesses.csv"
    )

    witnesses = witnesses[
        np.isfinite(witnesses.rms_uV)
        & (witnesses.rms_uV <= 2)
        & (witnesses.peak_uV <= 10)
    ]

    models, center, scale, hashes = x.load_models()

    hashes.update({
        "script": x.sha(Path(__file__)),
        "x4a_script": x.sha(Path(x.__file__)),
        "selected": x.sha(
            REFERENCE / "selected_witnesses.csv"
        ),
        "witnesses": x.sha(
            x.SOURCE / "witnesses.csv"
        ),
        "patients": len(selected),
    })

    fingerprint = hashlib.sha256(
        json.dumps(
            hashes, sort_keys=True
        ).encode()
    ).hexdigest()[:20]

    from experiments.output_directory import output_directory
    output = output_directory('distributed_explanations', fingerprint)
    output.mkdir(parents=True, exist_ok=True)

    lock = (output / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    if (output / "DONE.txt").exists():
        print("DONE | Existing run", output)
        return

    (output / "provenance.json").write_text(
        json.dumps(hashes, indent=2)
    )

    archives = x.inv.archive_index()

    reference = pd.read_csv(
        REFERENCE / "patient_results.csv"
    ).set_index(["ecg_id", "class"])

    rows = []
    manifest = []

    print("\n=== X4-B | DISTRIBUTED AMBIGUITY ===")
    print("Patients:", len(selected))
    print("Output:", output)

    for number, w in enumerate(
        selected.itertuples(index=False), 1
    ):
        eid = int(w.ecg_id)

        raw, baseline = x.read_tensor(
            archives[eid]
        )

        changes = prepare(
            raw,
            baseline,
            witnesses[witnesses.ecg_id == eid],
            w,
        )

        original, _ = x.frozen.encode(
            raw, baseline, center, scale
        )

        pieces = [original]
        conditions = []

        total = raw.shape[0] * raw.shape[1]

        for level, fraction in LEVELS:
            count = (
                1 if fraction is None
                else max(
                    1,
                    int(np.ceil(
                        fraction * len(changes)
                    )),
                )
            )

            for arm in ("equivalent", "control"):
                candidate, waveform_rms = construct(
                    raw, changes, count, arm
                )

                encoded, _ = x.frozen.encode(
                    candidate,
                    baseline,
                    center,
                    scale,
                )

                delta = (
                    encoded.astype(np.float64)
                    - original
                )

                mask = np.zeros(
                    original.shape[:2],
                    dtype=bool,
                )

                for lead, beat, *_ in changes[:count]:
                    mask[beat, lead] = True

                conditions.append({
                    "arm": arm,
                    "level": level,
                    "affected_lead_beats": count,
                    "eligible_lead_beats": len(changes),
                    "total_lead_beats": total,
                    "coverage": count / total,
                    "eligible_coverage":
                        count / len(changes),
                    "global_waveform_rmse_uV":
                        waveform_rms,
                    "feature_rmse":
                        np.sqrt(np.mean(delta**2)),
                    "affected_feature_rmse":
                        np.sqrt(
                            np.mean(delta[mask]**2)
                        ),
                })

                pieces.append(encoded)

        p, a = x.predict(models, pieces)

        p_mean = p.mean(axis=0)
        a_mean = a.mean(axis=0)

        # Reproduce X4-A before accepting distributed results.
        for k, name in enumerate(x.CLASSES):
            old = reference.loc[(eid, name)]

            np.testing.assert_allclose(
                p_mean[0, k],
                old.original_probability,
                atol=2e-6,
                rtol=0,
            )

            np.testing.assert_allclose(
                p_mean[1, k],
                old.equivalent_probability,
                atol=2e-6,
                rtol=0,
            )

            np.testing.assert_allclose(
                p_mean[2, k],
                old.control_probability,
                atol=2e-6,
                rtol=0,
            )

        for j, condition in enumerate(
            conditions, 1
        ):
            for k, name in enumerate(x.CLASSES):
                original_p = p_mean[0, k]
                candidate_p = p_mean[j, k]

                rows.append({
                    "ecg_id": eid,
                    "patient_id": w.patient_id,
                    "class": name,
                    **condition,
                    "original_probability":
                        original_p,
                    "probability":
                        candidate_p,
                    "probability_drift":
                        abs(candidate_p-original_p),
                    "max_seed_probability_drift":
                        np.max(np.abs(
                            p[:, j, k] - p[:, 0, k]
                        )),
                    "attention_tv":
                        .5*np.abs(
                            a_mean[j, k]
                            - a_mean[0, k]
                        ).sum(),
                    "attention_cosine":
                        x.cosine(
                            a_mean[0, k],
                            a_mean[j, k],
                        ),
                })

        for rank, change in enumerate(changes):
            lead, beat, equivalent, control, rms, crms = change

            manifest.append({
                "ecg_id": eid,
                "rank": rank,
                "lead": x.LEADS[lead],
                "beat_index": beat,
                "equivalent_rmse_uV": rms,
                "control_rmse_uV": crms,
            })

        if number % 16 == 0 or number == len(selected):
            x.save_csv(
                pd.DataFrame(rows),
                output / "patient_results.csv",
            )

            x.save_csv(
                pd.DataFrame(manifest),
                output / "perturbation_manifest.csv",
            )

            elapsed = perf_counter() - start

            eta = (
                elapsed / number
                * (len(selected)-number)
            )

            print(
                f"PASS | {number}/{len(selected)} "
                f"| ETA {eta/60:.2f} min",
                flush=True,
            )

    df = pd.DataFrame(rows)

    expected = (
        len(selected)
        * len(LEVELS)
        * 2
        * len(x.CLASSES)
    )

    x.require(
        len(df) == expected,
        "Incomplete evaluation",
    )

    summarize(df, output)

    (output / "DONE.txt").write_text(
        f"Patients: {len(selected)}\n"
        f"Rows: {len(df)}\n"
        f"Elapsed seconds: "
        f"{perf_counter()-start:.2f}\n"
    )

    print("\nDONE | X4-B", output)


if __name__ == "__main__":
    main()
