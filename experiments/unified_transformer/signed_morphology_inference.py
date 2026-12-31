"""Integrated physiological, rhythm and signed-morphology Transformer."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from experiments.unified_transformer import (
    rhythm_summary_inference as s,
    rhythm_sequence_transformer as r,
    beat_variability_inference as c,
    signed_morphology as u,
    cross_lead_geometry as g,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/signed_morphology_inference/v1"

SEEDS = (44, 45, 46)

BATCH = 24
DRAWS = 10000

BASE_FILES = (
    "physiological_model.pt",
    "variability_heads.pt",
    "rhythm_summary_heads.pt",
)

COMPETITOR = (
    Path.home()
    / "tcg-runs/u15g2.p2OfXK/matched_predictions.npz"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class IntegratedTransformer:
    """Independent inference using fitted tensors and frozen heads."""

    def __init__(self, directory):
        directory = Path(directory)

        saved = torch.load(
            directory / "signed_morphology_heads.pt",
            map_location="cpu",
            weights_only=True,
        )

        require(
            saved["format"] == "tcg-signed-morphology-inference-v1",
            "Invalid bundle format",
        )

        require(tuple(saved["seeds"]) == SEEDS, "Seed mismatch")

        for name, expected in saved["base_files"].items():
            require(
                s.digest(directory / name) == expected,
                f"Incompatible base file: {name}",
            )

        self.prior = s.SummaryTransformer(directory)

        self.codes = [str(x) for x in self.prior.codes]

        self.targets = [str(x) for x in saved["codes"]]

        require(len(self.codes) == 92, "Expanded vocabulary")
        require(len(self.targets) == 28, "Morphology vocabulary")
        require(
            not set(self.targets) & u.PROTECTED,
            "Protected diagnostic overlap",
        )

        self.cols = np.array([
            self.codes.index(k) for k in self.targets
        ])

        require((self.cols < 71).all(), "Non-native target")

        self.grid = saved["grid"].numpy()
        self.center = saved["center"].numpy()
        self.scale = saved["scale"].numpy()

        require(self.grid.shape == (48,), "Sampling grid")
        require(self.center.shape == (12, 48), "Center dimensions")
        require(self.scale.shape == (12, 48), "Scale dimensions")
        require(np.isfinite(self.center).all(), "Invalid center")
        require(np.isfinite(self.scale).all(), "Invalid scale")
        require((self.scale > 0).all(), "Nonpositive scale")

        self.heads = []

        for seed in SEEDS:
            head = u.MorphologyHead(len(self.cols))

            head.load_state_dict(
                saved["states"][seed], strict=True
            )

            self.heads.append(
                head.eval().requires_grad_(False)
            )

        self.children = []

        for j, child in enumerate(self.codes[71:], 71):
            parent = self.codes.index(
                child.rsplit("_", 1)[0]
            )

            if parent in self.cols:
                self.children.append((j, parent))

        self.affected = np.r_[
            self.cols,
            np.array(
                [j for j, _ in self.children],
                dtype=int,
            ),
        ]

        self.other = np.setdiff1d(
            np.arange(92), self.affected
        )

    @torch.inference_mode()
    def __call__(self, records):
        records = list(records)

        require(len(records) > 0, "Empty inference batch")

        previous = self.prior(records)

        original_members = np.asarray(
            previous["members"], dtype=np.float64
        )

        original = np.asarray(
            previous["probabilities"], dtype=np.float64
        )

        members = original_members.copy()
        probabilities = original.copy()

        eligible = np.asarray(
            previous["eligible"], dtype=bool
        )

        idx = np.flatnonzero(eligible)

        raw = np.zeros(
            (len(records), 12, 48), dtype=np.float64
        )

        if len(idx):
            chosen = [records[i] for i in idx]

            for i, record in zip(idx, chosen):
                raw[i] = u.template(record, self.grid)

            normalized = np.clip(
                (raw[idx] - self.center) / self.scale,
                -10, 10,
            ).astype(np.float32)

            summary = previous["context"][
                idx, :132
            ].reshape(len(idx), 12, 11)

            features = np.concatenate([
                summary,
                normalized,
            ], axis=-1).astype(np.float32)

            require(
                features.shape == (len(idx), 12, 59),
                "Signed morphology feature dimensions",
            )

            # Recover the original physiological logits used
            # for training these unaffected native statements.
            base = self.prior.prior.base(chosen)

            logits = (
                base["native_logits"].astype(np.float64)
                + base["corrections"].astype(np.float64)
            )[:, :, self.cols]

            s.compare(
                expit(logits),
                original_members[:, idx][:, :, self.cols],
                atol=3e-6,
            )

            x = torch.from_numpy(features)

            for k, head in enumerate(self.heads):
                shift = head(x).numpy().astype(np.float64)

                require(
                    shift.shape == (len(idx), len(self.cols)),
                    "Residual dimensions",
                )

                require(
                    np.isfinite(shift).all(),
                    "Nonfinite morphology residual",
                )

                members[k][np.ix_(idx, self.cols)] = expit(
                    logits[k] + shift
                )

                # Preserve conditional infarction-stage estimates.
                for child, parent in self.children:
                    p = original_members[k, idx, parent]

                    require(
                        (p > 0).all(),
                        "Undefined staging probability",
                    )

                    conditional = (
                        original_members[k, idx, child] / p
                    )

                    require(
                        np.all(
                            (conditional >= 0)
                            & (conditional <= 1 + 1e-6)
                        ),
                        "Invalid conditional stage",
                    )

                    members[k, idx, child] = (
                        members[k, idx, parent] * conditional
                    )

            probabilities[np.ix_(idx, self.affected)] = (
                members[:, idx][:, :, self.affected].mean(axis=0)
            )

        np.testing.assert_array_equal(
            members[:, :, self.other],
            original_members[:, :, self.other],
        )

        np.testing.assert_array_equal(
            probabilities[:, self.other],
            original[:, self.other],
        )

        np.testing.assert_array_equal(
            probabilities[~eligible],
            original[~eligible],
        )

        s.hierarchy(members, self.codes)
        s.hierarchy(probabilities, self.codes)

        return {
            "members": members,
            "probabilities": probabilities,
            "prior": original,
            "eligible": eligible,
            "templates": raw,
        }


def matched_benchmark(old, current, work):
    print("\n=== MATCHED COMPETITIVE BENCHMARK ===")

    if not COMPETITOR.is_file():
        print("NOTE | Comparator archive unavailable:", COMPETITOR)
        return

    match = s.read(COMPETITOR)

    lookup = {
        int(ecg): i
        for i, ecg in enumerate(old["ecg_id"])
    }

    idx = np.array([
        lookup[int(ecg)] for ecg in match["ecg_id"]
    ])

    np.testing.assert_array_equal(
        old["patient_id"][idx], match["patient_id"]
    )

    np.testing.assert_array_equal(
        old["codes"][:71], match["codes"]
    )

    np.testing.assert_array_equal(
        old["target"][idx, :71], match["target"]
    )

    support = match["supported"].astype(bool)

    require(support.sum() == 35, "Comparator support")

    np.testing.assert_array_equal(
        support, old["supported_native"]
    )

    y = match["target"]

    systems = [str(x) for x in match["systems"]]

    scores = {
        "TCG_U23": current[idx, :71],
        "TCG_U21": old["probabilities"][idx, :71],
    }

    for name in (
        "GE_features",
        "Glasgow_features",
        "ECGDeli_features",
    ):
        scores[name] = match["probabilities"][
            systems.index(name)
        ]

    rows = []

    for name, p in scores.items():
        auc35, ap35 = s.metrics(y, p, support)

        auc71, ap71 = s.metrics(
            y, p, match["evaluable"].astype(bool)
        )

        rows.append({
            "system": name,
            "AUROC35": auc35,
            "AP35": ap35,
            "AUROC71": auc71,
            "AP71": ap71,
        })

    table = pd.DataFrame(rows)

    print("Matched recordings:", len(y))
    print("Matched patients:", len(np.unique(match["patient_id"])))
    print(table.sort_values("AP35", ascending=False).to_string(index=False))

    table.to_csv(
        work / "competitive_metrics.csv", index=False
    )

    columns = np.flatnonzero(support)
    names = list(scores)

    prepared = [
        [
            g.ap_prepare(y[:, j], scores[name][:, j])
            for j in columns
        ]
        for name in names
    ]

    def evaluate(weights):
        ap = np.array([
            np.mean([
                g.weighted_ap(p, weights)
                for p in group
            ])
            for group in prepared
        ])

        return ap[0] - ap[1:]

    observed = evaluate(np.ones(len(y)))

    unique, inverse = np.unique(
        match["patient_id"], return_inverse=True
    )

    rng = np.random.default_rng(2304)

    draws = np.empty((DRAWS, len(names) - 1))

    accepted = 0
    rejected = 0

    while accepted < DRAWS:
        sample = rng.integers(
            0, len(unique), len(unique)
        )

        weights = np.bincount(
            sample, minlength=len(unique)
        )[inverse].astype(np.float64)

        result = evaluate(weights)

        if not np.isfinite(result).all():
            rejected += 1
            require(rejected < DRAWS, "Excess rejected draws")
            continue

        draws[accepted] = result
        accepted += 1

        if accepted % 1000 == 0:
            print(f"Competitive bootstrap {accepted}/{DRAWS}", flush=True)

    se = draws.std(axis=0, ddof=1)

    require((se > 0).all(), "Degenerate competitive bootstrap")

    critical = np.quantile(
        np.max(
            np.abs((draws - observed) / se),
            axis=1,
        ),
        0.95,
    )

    lower = observed - critical * se
    upper = observed + critical * se

    intervals = pd.DataFrame({
        "contrast": [
            f"TCG_U23-{name}" for name in names[1:]
        ],
        "metric": "AP35",
        "difference": observed,
        "lower": lower,
        "upper": upper,
        "outcome": np.where(
            lower > 0, "higher",
            np.where(upper < 0, "lower", "inconclusive"),
        ),
    })

    print("\n=== SIMULTANEOUS COMPETITIVE AP CONTRASTS ===")
    print(intervals.to_string(index=False))

    print("Critical value:", critical)
    print("Rejected draws:", rejected)

    intervals.to_csv(
        work / "competitive_intervals.csv", index=False
    )

    np.savez_compressed(
        work / "competitive_bootstrap.npz",
        draws=draws,
        contrasts=intervals["contrast"].to_numpy(dtype=str),
    )


def main():
    torch.set_num_threads(2)

    print("=== U23-B | SIGNED MORPHOLOGY INTEGRATION ===")

    require(not OUT.exists(), f"Output exists: {OUT}")

    old_path = s.verify_file(s.OUT, "predictions.npz")
    ref_path = s.verify_file(u.OUT, "predictions.npz")
    heads_path = s.verify_file(u.OUT, "heads.pt")
    templates_path = s.verify_file(u.OUT, "templates.npz")
    intervals_path = s.verify_file(u.OUT, "intervals.csv")

    paths = [
        old_path, ref_path, heads_path, templates_path, intervals_path,
        Path(c.QRS),
    ]

    for name in BASE_FILES:
        paths.append(s.verify_file(s.OUT, name))

    if COMPETITOR.is_file():
        paths.append(COMPETITOR)

    hashes = {
        str(path): s.digest(path) for path in paths
    }

    manifest = json.loads(
        (u.OUT / "manifest.json").read_text()
    )

    require(
        manifest["source_sha256"] == s.digest(Path(u.__file__)),
        "Signed morphology source changed",
    )

    require(
        manifest["inputs_sha256"][str(old_path)]
        == s.digest(old_path),
        "U21 source prediction mismatch",
    )

    intervals = pd.read_csv(intervals_path)

    required = {
        "real-baseline",
        "real-summary",
        "real-permuted",
    }

    gate = intervals[
        intervals["contrast"].isin(required)
    ]

    require(
        set(gate["contrast"]) == required,
        "Missing integration criterion",
    )

    require(
        (gate["lower"] > 0).all(),
        "Integration criterion not met",
    )

    print("PASS | All three significant morphology contrasts")

    old = s.read(old_path)
    reference = s.read(ref_path)
    templates = s.read(templates_path)

    for key in (
        "ecg_id", "patient_id", "codes", "target", "eligible",
    ):
        np.testing.assert_array_equal(
            old[key], reference[key]
        )

    arm_names = list(reference["arms"].astype(str))
    arm = arm_names.index("real")
    baseline = arm_names.index("baseline")

    np.testing.assert_array_equal(
        old["probabilities"],
        reference["probabilities"][baseline],
    )

    np.testing.assert_array_equal(
        old["member_probabilities"],
        reference["member_probabilities"][baseline],
    )

    # The original archive contains NumPy string scalars.
    # Restrict loading to the required scalar types.
    allowed = [
        np._core.multiarray.scalar,
        np.dtype,
        np.str_,
        type(np.dtype("U1")),
    ]

    with torch.serialization.safe_globals(allowed):
        saved = torch.load(
            heads_path,
            map_location="cpu",
            weights_only=True,
        )

    require(
        saved["format"] == "tcg-signed-morphology-v1",
        "Unexpected training bundle",
    )

    require(tuple(saved["seeds"]) == SEEDS, "Source seeds")

    np.testing.assert_array_equal(
        saved["grid"].numpy(), templates["grid"]
    )

    (
        frame, ids, patient, fold, train, eligible_dev, dev,
        eligible, native_codes, _, target,
        sequence, neutral, context, valid,
        q, order, normalization,
    ) = r.prepare({})

    dev = np.asarray(dev, dtype=int)

    np.testing.assert_array_equal(ids[dev], old["ecg_id"])
    np.testing.assert_array_equal(patient[dev], old["patient_id"])
    np.testing.assert_array_equal(eligible[dev], old["eligible"])
    np.testing.assert_array_equal(ids, templates["ecg_id"])
    np.testing.assert_array_equal(patient, templates["patient_id"])

    expected_templates = templates["values_mV"][dev].copy()

    del sequence, neutral, context, valid, templates

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".u23b-", dir=OUT.parent
    ) as temporary:
        work = Path(temporary) / "bundle"
        work.mkdir()

        base_hashes = {}

        for name in BASE_FILES:
            source = s.OUT / name

            shutil.copy2(source, work / name)

            require(
                s.digest(source) == s.digest(work / name),
                "Model copy integrity",
            )

            base_hashes[name] = s.digest(source)

        torch.save({
            "format": "tcg-signed-morphology-inference-v1",
            "seeds": list(SEEDS),
            "codes": [str(k) for k in saved["codes"]],
            "grid": saved["grid"],
            "center": saved["center"],
            "scale": saved["scale"],
            "base_files": base_hashes,
            "states": {
                seed: saved["states"][seed]["real"]
                for seed in SEEDS
            },
        }, work / "signed_morphology_heads.pt")

        model = IntegratedTransformer(work)

        print("PASS | All three integrated signed-morphology heads")
        print("Updated native statements:", len(model.cols))
        print("Dependent stage estimates:", len(model.children))

        errors = {
            "templates": 0.0,
            "prior": 0.0,
            "members": 0.0,
            "probabilities": 0.0,
        }

        all_members = []
        all_scores = []

        for start in range(0, len(dev), BATCH):
            stop = min(start + BATCH, len(dev))
            selected = dev[start:stop]

            records = []

            for i in selected:
                row = frame.iloc[i]
                path = Path(row.archive)

                require(
                    s.digest(path) == row.sha256,
                    f"Tensor changed: {path}",
                )

                j = int(order[i])

                peaks = q["qrs_samples"][
                    q["offsets"][j]:q["offsets"][j+1]
                ]

                records.append(
                    c.read_record(path, int(ids[i]), peaks)
                )

            actual = model(records)

            sl = slice(start, stop)
            mask = old["eligible"][sl]

            np.testing.assert_array_equal(
                actual["eligible"], mask
            )

            errors["templates"] = max(
                errors["templates"],
                s.compare(
                    actual["templates"][mask],
                    expected_templates[sl][mask],
                ),
            )

            errors["prior"] = max(
                errors["prior"],
                s.compare(
                    actual["prior"],
                    old["probabilities"][sl],
                    atol=5e-6,
                ),
            )

            errors["members"] = max(
                errors["members"],
                s.compare(
                    actual["members"],
                    reference["member_probabilities"][arm, :, sl],
                    atol=5e-6,
                ),
            )

            errors["probabilities"] = max(
                errors["probabilities"],
                s.compare(
                    actual["probabilities"],
                    reference["probabilities"][arm, sl],
                    atol=5e-6,
                ),
            )

            all_members.append(actual["members"])
            all_scores.append(actual["probabilities"])

            if stop % 480 == 0 or stop == len(dev):
                print(f"Verified {stop}/{len(dev)}", flush=True)

        members = np.concatenate(all_members, axis=1)
        probabilities = np.concatenate(all_scores)

        print("\n=== MAXIMUM NUMERICAL ERRORS ===")
        print(json.dumps(errors, indent=2))

        truth = old["target"]

        supported = np.r_[
            old["supported_native"],
            np.zeros(21, dtype=bool),
        ]

        evaluable = (
            (truth.sum(axis=0) > 0)
            & (truth.sum(axis=0) < len(truth))
        )

        scopes = {
            "supported35": supported,
            "native71": np.arange(92) < 71,
            "evaluable83": evaluable,
        }

        results = []

        for scope, mask in scopes.items():
            for name, scores in (
                ("U21", old["probabilities"]),
                ("U23", probabilities),
                ("archived_U23", reference["probabilities"][arm]),
            ):
                auc, ap = s.metrics(truth, scores, mask)

                results.append({
                    "scope": scope,
                    "model": name,
                    "AUROC": auc,
                    "AP": ap,
                })

        performance = pd.DataFrame(results)

        print("\n=== VERIFIED INTEGRATED PERFORMANCE ===")
        print(performance.to_string(index=False))

        performance.to_csv(
            work / "metrics.csv", index=False
        )

        np.savez_compressed(
            work / "predictions.npz",
            ecg_id=old["ecg_id"],
            patient_id=old["patient_id"],
            codes=old["codes"],
            target=truth,
            eligible=old["eligible"],
            supported_native=old["supported_native"],
            seeds=np.array(SEEDS),
            member_probabilities=members,
            probabilities=probabilities,
        )

        matched_benchmark(old, probabilities, work)

        for path, expected in hashes.items():
            require(
                s.digest(path) == expected,
                f"Changed source artifact: {path}",
            )

        metadata = {
            "git_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT, text=True,
            ).strip(),
            "source_sha256": s.digest(Path(__file__)),
            "inputs_sha256": hashes,
            "outputs_sha256": {
                file.name: s.digest(file)
                for file in work.iterdir()
            },
            "maximum_errors": errors,
            "statements": 92,
            "selection": "development_signed_morphology",
            "held_out_access": False,
        }

        (work / "manifest.json").write_text(
            json.dumps(metadata, indent=2)
        )

        require(not OUT.exists(), "Output collision")
        work.rename(OUT)

    print("PASS | Independent fitted-tensor inference")
    print("PASS | All three integrated Transformer members")
    print("PASS | Seven protected PVC and rhythm outputs")
    print("PASS | All 92 output statements")
    print("PASS | Nine hierarchical stage pairs")
    print("PASS | Original artifacts unchanged")
    print("PASS | No fold-9/10 evaluation")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
