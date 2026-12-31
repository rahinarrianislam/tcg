"""Exploratory follow-up comparisons of the completed U21 candidates."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.unified_transformer import rhythm_sequence_transformer as r
from experiments.unified_transformer import physiological_benchmark as bench
from experiments.unified_transformer import verify_physiological_inference as v

ROOT = r.ROOT

OUT = ROOT / "results/rhythm_sequence_statistics/v1"

DRAWS = 10000


def run(out, hashes):
    manifest_path = r.OUT/"manifest.json"
    hashes[manifest_path] = v.digest(manifest_path)
    manifest = json.loads(manifest_path.read_text())

    def read(name):
        path = r.OUT/name
        hashes[path] = v.digest(path)

        assert hashes[path] == manifest["outputs"][name], path

        return v.read(path)

    matched = read("matched_predictions.npz")
    full = read("predictions.npz")

    names = matched["systems"].astype(str).tolist()
    codes = matched["codes"].astype(str)
    y = matched["target"].astype(bool)
    scores = matched["probabilities"]

    np.testing.assert_array_equal(codes, r.CODES)
    assert len(matched["ecg_id"]) == 2165
    assert len(np.unique(matched["patient_id"])) == 1876

    arms = full["arms"].astype(str).tolist()
    expanded = full["codes"].astype(str).tolist()

    cols = np.array([
        expanded.index(code) for code in codes
    ])

    j = v.align(
        full["ecg_id"], matched["ecg_id"]
    )

    np.testing.assert_array_equal(
        full["patient_id"][j], matched["patient_id"]
    )

    np.testing.assert_array_equal(
        full["target"][j][:, cols], y
    )

    for arm in arms:
        np.testing.assert_array_equal(
            full["probabilities"][arms.index(arm)][j][:, cols],
            scores[names.index(arm)],
        )

    untouched = ~np.isin(np.arange(92), cols)

    for arm in arms:
        np.testing.assert_array_equal(
            full["probabilities"][arms.index(arm)][:, untouched],
            full["probabilities"][arms.index("baseline")][:, untouched],
        )

    print("PASS | Candidate, statement and patient alignment")
    print("PASS | PVC and remaining 85 statements unchanged")

    point = np.stack([
        bench.metrics(y, score)
        for score in scores
    ])

    print("\n=== CANDIDATE AP DIFFERENCES ===")

    base = point[names.index("baseline"), :, 1]

    table = pd.DataFrame(
        point[:, :, 1]-base,
        index=names,
        columns=codes,
    )

    table["macro6"] = table.mean(axis=1)

    other = ~np.isin(codes, ["PAC", "PACE"])

    table["macro4_without_PAC_PACE"] = (
        table[codes[other]].mean(axis=1)
    )

    table.to_csv(out/"candidate_AP_differences.csv")

    print(table.round(6).to_string())

    pairs = [
        (arm, "baseline")
        for arm in arms
        if arm != "baseline"
    ]

    pairs += [
        ("summary_bce", arm)
        for arm in arms
        if arm not in ("baseline", "summary_bce")
    ]

    pairs += [
        ("summary_bce", name)
        for name in r.COMPARATORS
    ]

    left = np.array([
        names.index(a) for a, _ in pairs
    ])

    right = np.array([
        names.index(b) for _, b in pairs
    ])

    contrasts = [
        f"{a}-{b}" for a, b in pairs
    ]

    _, patient = np.unique(
        matched["patient_id"],
        return_inverse=True,
    )

    n = patient.max()+1

    plans = [
        [
            bench.plan(y[:, k], score[:, k], patient)
            for k in range(len(codes))
        ]
        for score in scores
    ]

    exact = np.stack([
        np.stack([
            bench.weighted(
                plan,
                np.ones((1, n), dtype=np.int16),
            )[0]
            for plan in system
        ])
        for system in plans
    ])

    np.testing.assert_allclose(
        exact, point, atol=1e-12, rtol=0
    )

    print("PASS | Weighted metric reproduction")

    rng = np.random.default_rng(20270122)

    draws = []
    accepted = rejected = 0

    while accepted < DRAWS:
        w = bench.weights(
            rng, n,
            min(64, DRAWS-accepted),
        )

        values = np.stack([
            np.stack([
                bench.weighted(plan, w)
                for plan in system
            ], axis=1)
            for system in plans
        ], axis=1)

        good = np.isfinite(values).all(
            axis=(1, 2, 3)
        )

        rejected += int((~good).sum())

        values = values[good]

        draws.append(
            values[:, left]-values[:, right]
        )

        accepted += len(values)

        assert rejected < DRAWS

        if accepted % 1024 == 0 or accepted == DRAWS:
            print(
                f"Bootstrap {accepted}/{DRAWS}",
                flush=True,
            )

    draws = np.concatenate(draws)
    difference = point[left]-point[right]

    print("\n=== EXPLORATORY SIMULTANEOUS MACRO CONTRASTS ===")

    macro_point = np.stack([
        difference[:, :, 1].mean(1),
        difference[:, other, 1].mean(1),
        difference[:, :, 0].mean(1),
    ], axis=-1)

    macro_draws = np.stack([
        draws[:, :, :, 1].mean(2),
        draws[:, :, other, 1].mean(2),
        draws[:, :, :, 0].mean(2),
    ], axis=-1)

    bench.intervals(
        macro_point,
        macro_draws,
        contrasts,
        ("AP6", "AP4_without_PAC_PACE", "AUROC6"),
        out/"macro_intervals",
    )

    print("\n=== EXPLORATORY STATEMENT AP CONTRASTS ===")

    bench.intervals(
        difference[:, :, 1],
        draws[:, :, :, 1],
        contrasts,
        tuple(codes),
        out/"statement_AP_intervals",
    )

    common_path = r.u.BENCHMARK/"matched_predictions.npz"

    hashes[common_path] = v.digest(common_path)

    common = v.read(common_path)

    ix = v.align(
        full["ecg_id"], common["ecg_id"]
    )

    np.testing.assert_array_equal(
        full["target"][ix, :71], common["target"]
    )

    np.testing.assert_array_equal(
        full["patient_id"][ix], common["patient_id"]
    )

    supported = full["supported_native"].astype(bool)

    np.testing.assert_array_equal(
        supported, common["supported"]
    )

    assert supported.sum() == 35

    comparison = {
        arm: full["probabilities"][a][ix, :71]
        for a, arm in enumerate(arms)
    }

    systems = common["systems"].astype(str).tolist()

    for name in r.COMPARATORS:
        comparison[name] = common["probabilities"][
            systems.index(name)
        ]

    rows = []

    for name, p in comparison.items():
        metric = bench.metrics(
            common["target"].astype(bool), p
        )

        rows.append((
            name,
            *metric[supported].mean(0),
            *metric.mean(0),
        ))

    competitive = pd.DataFrame(
        rows,
        columns=[
            "system", "AUROC35", "AP35",
            "AUROC71", "AP71",
        ],
    )

    competitive.to_csv(
        out/"complete_matched_benchmark.csv",
        index=False,
    )

    print("\n=== COMPLETE MATCHED COMPETITIVE BENCHMARK ===")
    print("Recordings:", len(ix))

    print(
        competitive.sort_values(
            "AP35", ascending=False
        ).round(6).to_string(index=False)
    )

    print("Rejected bootstrap draws:", rejected)


def main():
    assert not OUT.exists(), OUT

    hashes = {
        Path(__file__).resolve(): v.digest(__file__),
        Path(r.__file__).resolve(): v.digest(r.__file__),
        Path(bench.__file__).resolve(): v.digest(bench.__file__),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=OUT.parent
    ) as temporary:
        work = Path(temporary)/"v1"
        work.mkdir()

        run(work, hashes)

        assert all(
            v.digest(path) == sha
            for path, sha in hashes.items()
        )

        manifest = {
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                text=True,
            ).strip(),
            "bootstrap_draws": DRAWS,
            "scope":
                "Exploratory follow-up after U21; "
                "same development cohort; "
                "no automatic candidate promotion",
            "inputs_sha256": {
                str(path): sha
                for path, sha in hashes.items()
            },
            "outputs": {
                path.name: v.digest(path)
                for path in work.iterdir()
                if path.is_file()
            },
        }

        (work/"manifest.json").write_text(
            json.dumps(manifest, indent=2)+"\n"
        )

        assert not OUT.exists()
        work.rename(OUT)

    print("\nPASS | Complete candidate comparisons")
    print("PASS | Original artifacts preserved")
    print("PASS | No retraining or held-out evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
