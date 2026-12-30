"""Evaluate diagnosis-specific responses to finite TCG waveform changes."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

from experiments.representation import u6a_native_queries as a
from reproducibility.provenance import run

ac = a.ssl.ac
geo = ac.geo

SOURCE = Path(
    "results/u6a_native_queries_v1/20261228_203611_561511"
)
EXPLANATIONS = Path(
    "results/u6b_diagnostic_shapley_v1/20261228_204141_959811"
)
ROOT = Path("results/u6c_waveform_interventions_v1")

CODES = ("1AVB", "LAO/LAE", "LVH")
MODELS = ("frozen_ssl", "parent_control", "native_query")
PARENTS = [0, 1, 1]
DEVICE = ac.DEVICE
SEED = 20261229

LOW = np.array([
    [0, -240, 3], [0, -240, 3],
    [0, -60, 2], [0, -60, 2],
    [0, -10, 2], [0, -10, 2],
    [0, 15, 2], [0, 15, 2],
    [-6, 110, 5], [-6, 110, 5],
], dtype=float)

HIGH = np.array([
    [3, -70, 45], [3, -70, 45],
    [3, -15, 25], [3, -15, 25],
    [10, 10, 25], [10, 10, 25],
    [5, 80, 30], [5, 80, 30],
    [6, 460, 120], [6, 460, 150],
], dtype=float)

INTERVENTIONS = {
    "P_earlier": (10.0, 20.0),
    "P_dilation": (0.10, 0.20),
    "P_gain": (0.10, 0.20),
    "QRS_gain": (0.10, 0.20),
    "T_gain": (0.10, 0.20),
}

REGIONS = {
    "P_earlier": (-250, -60),
    "P_dilation": (-250, -60),
    "P_gain": (-250, -60),
    "QRS_gain": (-60, 100),
    "T_gain": (100, 550),
}

COMPONENTS = {
    "P_earlier": slice(0, 2),
    "P_dilation": slice(0, 2),
    "P_gain": slice(0, 2),
    "QRS_gain": slice(2, 8),
    "T_gain": slice(8, 10),
}


def candidate(x, name, dose):
    y = x.copy()

    if name == "P_earlier":
        y[..., :2, 1] -= dose

    elif name == "P_dilation":
        p = x[..., :2, 1]
        center = p.mean(axis=-1, keepdims=True)
        y[..., :2, 1] = center + (p - center) * (1 + dose)
        y[..., :2, 2] *= 1 + dose

    else:
        y[..., COMPONENTS[name], 0] *= 1 + dose

    return y


def within_bounds(x):
    return (
        (x >= LOW - 1e-7)
        & (x <= HIGH + 1e-7)
    ).all(axis=(-2, -1))


def independent_decode(x):
    t = np.arange(-90, 198) * 1000 / 360
    z = (t - x[..., 1, None]) / x[..., 2, None]

    c = ndtr(z)
    c[..., 8:, :] = ndtr(-z[..., 8:, :])

    signs = np.array([1, -1, -1, 1, 1, -1, -1, 1, 1, -1])

    return np.sum(
        c * (x[..., 0] * signs)[..., None],
        axis=-2,
    )


def perturb(x, name, dose, mask):
    s = COMPONENTS[name]

    proposed = candidate(x, name, dose)
    y = np.where(mask[..., None, None], proposed, x)

    np.testing.assert_array_equal(
        y[..., :s.start, :],
        x[..., :s.start, :],
    )
    np.testing.assert_array_equal(
        y[..., s.stop:, :],
        x[..., s.stop:, :],
    )

    assert within_bounds(y).all()

    return y


def verify():
    x = (LOW + HIGH)[None, None, :, :] / 2
    x[..., :2, 1] = [-170, -130]

    np.testing.assert_allclose(
        independent_decode(x),
        geo.decode(x),
        atol=1e-12,
    )

    for name, doses in INTERVENTIONS.items():
        mask = within_bounds(
            candidate(x, name, doses[-1])
        ) & within_bounds(
            candidate(x, name, -doses[-1])
        )

        assert mask.all()

        for dose in doses:
            for sign in (-1, 1):
                y = perturb(x, name, sign * dose, mask)

                np.testing.assert_allclose(
                    independent_decode(y),
                    geo.decode(y),
                    atol=1e-12,
                )

    print("PASS | Bounds, component isolation and independent decoder")


def load_head(path):
    model = a.Queries().to(DEVICE)

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.inference_mode()
def infer(encoder, heads, features):
    captured = []

    hook = encoder.norm.register_forward_hook(
        lambda m, args, output: captured.append(output)
    )

    try:
        xb = torch.from_numpy(
            np.ascontiguousarray(features, dtype=np.float32)
        ).to(DEVICE)

        valid = torch.ones(
            xb.shape[:2],
            dtype=torch.bool,
            device=DEVICE,
        )

        frozen, _ = encoder(xb, valid)
        assert len(captured) == 1

        tokens = captured[0]

        scores = torch.stack([
            frozen[:, PARENTS],
            heads[0](tokens),
            heads[1](tokens),
        ], dim=1)

        assert scores.shape == (len(features), 3, 3)

        return scores.cpu().numpy()

    finally:
        hook.remove()


def patient_values(values, patients, mask):
    frame = pd.DataFrame({
        "patient": patients[mask],
        "value": values[mask],
    })

    assert len(frame) > 0

    return frame.groupby("patient").value.mean().to_numpy()


def interval(values, rng):
    n = len(values)

    draws = rng.integers(
        0, n, size=(10000, n)
    )

    means = values[draws].mean(axis=1)

    alpha = 0.05 / 9

    return np.quantile(
        means, [alpha / 2, 1 - alpha / 2]
    )


def evaluate(out):
    verify()

    with np.load(
        EXPLANATIONS / "attributions.npz",
        allow_pickle=False,
    ) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        actual = z["actual"].astype(bool)
        eligible = z["eligible"].astype(bool)
        reference = z["coalition_logits"][:, 0, -1]

        np.testing.assert_array_equal(z["codes"], CODES)
        np.testing.assert_array_equal(z["models"], MODELS)

    assert len(ids) == 446
    assert len(set(ids)) == len(ids)
    assert actual.shape == eligible.shape == (446, 3)
    assert reference.shape == (446, 3, 3)

    positive = actual & eligible
    negative = ~positive.any(axis=1)

    assert positive.any(axis=1).sum() == 318
    assert negative.sum() == 128

    with np.load(a.CACHE, allow_pickle=False) as z:
        cache_ids = z["ecg_id"]
        features = z["features"]
        offsets = z["offsets"]
        center = z["center"]
        scale = z["scale"]

    assert len(set(cache_ids)) == len(cache_ids)
    lookup = {int(k): i for i, k in enumerate(cache_ids)}
    paths = ac.ac.archive_index()

    encoder = ac.HierarchicalTransformer(
        "H_physiological"
    ).to(DEVICE)

    source = torch.load(
        a.CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    encoder.load_state_dict(source["state_dict"], strict=True)
    encoder.eval()

    heads = [
        load_head(SOURCE / "parent_seed42.pt"),
        load_head(SOURCE / "native_seed42.pt"),
    ]

    t = np.arange(-90, 198) * 1000 / 360

    def encode(x, baseline):
        return np.clip(
            (ac.encode_beats(x, baseline) - center) / scale,
            -10, 10,
        ).astype(np.float32)

    rows = []

    for i, ecg_id in enumerate(ids):
        x, baseline = geo.read_tensor(
            paths[int(ecg_id)], ecg_id
        )

        assert within_bounds(x).all()

        clean_wave = geo.decode(x)
        clean = encode(x, baseline)

        index = lookup[int(ecg_id)]
        cached = features[
            offsets[index]:offsets[index + 1]
        ]

        np.testing.assert_allclose(
            clean, cached, atol=1e-5, rtol=1e-5
        )

        blocks = [clean]
        metadata = []

        for name, doses in INTERVENTIONS.items():
            maximum = doses[-1]

            mask = within_bounds(
                candidate(x, name, maximum)
            ) & within_bounds(
                candidate(x, name, -maximum)
            )

            start, stop = REGIONS[name]
            region = (t >= start) & (t <= stop)

            for dose in doses:
                for direction in (-1, 1):
                    y = perturb(
                        x, name, dose * direction, mask
                    )

                    wave = geo.decode(y)

                    if i < 5:
                        np.testing.assert_allclose(
                            wave,
                            independent_decode(y),
                            atol=1e-10,
                        )

                    difference = wave - clean_wave
                    energy = np.sum(difference ** 2)

                    metadata.append({
                        "intervention": name,
                        "dose": dose,
                        "direction": direction,
                        "modified_fraction": mask.mean(),
                        "rms_uV": 1000 * np.sqrt(
                            np.mean(difference ** 2)
                        ),
                        "regional_energy_fraction": (
                            np.sum(difference[..., region] ** 2)
                            / energy if energy > 0 else np.nan
                        ),
                    })

                    blocks.append(encode(y, baseline))

        scores = infer(
            encoder, heads, np.stack(blocks)
        ).astype(np.float64)

        np.testing.assert_allclose(
            scores[0],
            reference[i],
            atol=3e-4,
            rtol=1e-5,
        )

        for k, meta in enumerate(metadata, start=1):
            for m, model in enumerate(MODELS):
                for j, code in enumerate(CODES):
                    rows.append({
                        "ecg_id": int(ecg_id),
                        "patient_id": patients[i],
                        "diagnosis": code,
                        "model": model,
                        "positive": positive[i, j],
                        "eligible": eligible[i, j],
                        "control": negative[i],
                        **meta,
                        "original_logit": scores[0, m, j],
                        "modified_logit": scores[k, m, j],
                        "delta": scores[k, m, j] - scores[0, m, j],
                    })

        if (i + 1) % 32 == 0 or i + 1 == len(ids):
            print(f"INTERVENED {i + 1}/{len(ids)}")

    del features

    print("PASS | Original feature encoding and U6-B logits reproduced")

    out.mkdir(parents=True, exist_ok=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "interventions.csv", index=False)

    keys = [
        "ecg_id", "patient_id", "diagnosis", "model",
        "positive", "eligible", "control",
        "intervention", "dose",
    ]

    wide = df.pivot(
        index=keys,
        columns="direction",
        values="delta",
    ).reset_index()

    wide["symmetric_effect"] = wide[1] - wide[-1]

    descriptive = []

    for (name, code, model, dose), group in wide.groupby(
        ["intervention", "diagnosis", "model", "dose"]
    ):
        for label, mask in [
            ("positive", group.positive & group.eligible),
            ("shared_negative", group.control & group.eligible),
        ]:
            values = patient_values(
                group.symmetric_effect.to_numpy(),
                group.patient_id.to_numpy(),
                mask.to_numpy(),
            )

            descriptive.append({
                "intervention": name,
                "diagnosis": code,
                "model": model,
                "dose": dose,
                "group": label,
                "patients": len(values),
                "mean_effect": values.mean(),
                "median_effect": np.median(values),
                "positive_fraction": np.mean(values > 0),
            })

    summary = pd.DataFrame(descriptive)
    summary.to_csv(out / "effects.csv", index=False)

    print("\n=== WAVEFORM INTERVENTION QUALITY ===")

    quality = (
        df.drop_duplicates(
            ["ecg_id", "intervention", "dose", "direction"]
        )
        .groupby(["intervention", "dose"])[[
            "modified_fraction",
            "rms_uV",
            "regional_energy_fraction",
        ]]
        .median()
    )

    quality.to_csv(out / "waveform_quality.csv")
    print(quality.round(5).to_string())

    hypotheses = [
        ("1AVB", "P_earlier"),
        ("LAO/LAE", "P_dilation"),
        ("LVH", "QRS_gain"),
    ]

    primary = []
    rng = np.random.default_rng(SEED)

    for code, name in hypotheses:
        group = wide[
            (wide.diagnosis == code)
            & (wide.intervention == name)
            & (wide.dose == INTERVENTIONS[name][-1])
            & wide.positive
            & wide.eligible
        ]

        paired = group.pivot(
            index=["ecg_id", "patient_id"],
            columns="model",
            values="symmetric_effect",
        )

        assert not paired.isna().any().any()

        comparisons = {
            "native_effect": paired.native_query,
            "native_minus_frozen": (
                paired.native_query - paired.frozen_ssl
            ),
            "native_minus_parent": (
                paired.native_query - paired.parent_control
            ),
        }

        for contrast, values in comparisons.items():
            values = values.groupby(
                level="patient_id"
            ).mean().to_numpy()

            lower, upper = interval(values, rng)

            primary.append({
                "diagnosis": code,
                "intervention": name,
                "contrast": contrast,
                "patients": len(values),
                "effect": values.mean(),
                "adjusted_lower": lower,
                "adjusted_upper": upper,
            })

    primary = pd.DataFrame(primary)
    assert len(primary) == 9
    primary.to_csv(out / "primary_contrasts.csv", index=False)

    print("\n=== U6-C | PRIMARY CONTRASTS ===")
    print(primary.round(5).to_string(index=False))

    print("\n=== U6-C | NATIVE QUERY RESPONSE MATRIX ===")

    selected = summary[
        (summary.model == "native_query")
        & (summary.group == "positive")
        & summary.apply(
            lambda r: r.dose == INTERVENTIONS[r.intervention][-1],
            axis=1,
        )
    ]

    print(
        selected.pivot(
            index="diagnosis",
            columns="intervention",
            values="mean_effect",
        ).round(5).to_string()
    )

    print("PASS | Patient-clustered adjusted intervals")
    print("PASS | No model weights modified")
    print("PASS | No fold 9/10 or external evaluation")
    print("DONE |", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.out is not None:
        evaluate(args.out)
        return

    output = ROOT / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    with np.load(
        EXPLANATIONS / "attributions.npz",
        allow_pickle=False,
    ) as z:
        ids = z["ecg_id"]

    paths = ac.ac.archive_index()

    inputs = [
        SOURCE / "parent_seed42.pt",
        SOURCE / "native_seed42.pt",
        EXPLANATIONS / "attributions.npz",
        Path(a.CACHE),
        Path(a.CHECKPOINT),
        Path("experiments/explainability/protocols/U6C.md"),
    ] + [Path(paths[int(i)]) for i in ids]

    record = run(
        Path.cwd(),
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.explainability.u6c_waveform_interventions",
            "--out", str(output),
        ],
        inputs=inputs,
        outputs=[output],
        manifest_dir=Path("results/_provenance/u6c"),
        seeds=[SEED],
    )

    assert record["status"] == "completed", record["status"]


if __name__ == "__main__":
    main()
