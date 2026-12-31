"""Physiologically enhanced 92-statement Transformer inference."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.representation import ac15_hierarchical as ac
from experiments.representation import u9b_timing as timing
from experiments.representation import u10b1_fusion as fusion
from experiments.unified_transformer.archived_studies.v1.atrial_morphology import (
    u12a as atrial,
)
from experiments.unified_transformer.archived_studies.v1.temporal_attention import (
    experiment as temporal,
)


SEEDS = (44, 45, 46)
NATIVE = 71
EXPANDED = 92


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_checkpoint(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


def restore(module, state):
    module.load_state_dict(state, strict=True)
    return module.eval().requires_grad_(False)


class QRSAttention(nn.Module):
    """Statement-specific attention over twelve QRS lead measurements."""

    def __init__(self):
        super().__init__()

        self.query = nn.Parameter(torch.zeros(4, 71, 4))
        self.lead = nn.Parameter(torch.zeros(4, 12, 4))
        self.key = nn.Linear(2, 16, bias=False)
        self.value = nn.Parameter(torch.zeros(4, 12, 2, 4))
        self.read = nn.Parameter(torch.zeros(4, 71, 4))

    def forward(self, x):
        keys = (
            self.key(x)
            .reshape(-1, 12, 4, 4)
            .transpose(1, 2)
            + self.lead
        )

        attention = (
            (self.query @ keys.transpose(-1, -2)) / 2
        ).softmax(-1)

        values = (
            x[:, None, :, :, None] * self.value
        ).sum(-2)

        return (
            (attention @ values) * self.read
        ).sum((1, 3))


class AtrialAttention(nn.Module):
    """Lead-major attention over 96 atrial morphology coordinates."""

    def __init__(self):
        super().__init__()

        self.lead = nn.Parameter(torch.zeros(12, 16))
        self.feature = nn.Parameter(torch.zeros(8, 16))
        self.query = nn.Parameter(torch.zeros(4, 16))
        self.key = nn.Linear(2, 16, bias=False)
        self.coeff = nn.Parameter(torch.zeros(4, 96, 3))

    def forward(self, x):
        x = x.reshape(-1, 96, 2)
        z, missing = x.unbind(-1)

        identity = (
            self.lead[:, None] + self.feature[None, :]
        ).reshape(96, 16)

        keys = torch.tanh(self.key(x) + identity)

        weights = torch.softmax(
            torch.einsum(
                "bfi,ci->bcf", keys, self.query
            ) / 4.,
            dim=-1,
        )

        basis = torch.stack(
            [
                z.clamp_min(0),
                (-z).clamp_min(0),
                missing,
            ],
            dim=-1,
        )

        terms = weights * torch.einsum(
            "bfk,cfk->bcf", basis, self.coeff
        )

        return terms.sum(-1), terms


def condition(values, center, scale):
    """Apply training-derived robust normalization and missingness."""

    require(
        torch.isfinite(center).all()
        and torch.isfinite(scale).all()
        and (scale > 0).all(),
        "Invalid physiological normalization",
    )

    require(
        not torch.isinf(values).any(),
        "Infinite physiological measurement",
    )

    valid = torch.isfinite(values)

    z = torch.asinh(
        (torch.where(valid, values, center) - center)
        / scale
    )

    return torch.stack(
        [z, ~valid], dim=-1
    ).float()


def capture(layer, function):
    """Recover the representation used by an existing readout."""

    outputs = []

    handle = layer.register_forward_hook(
        lambda module, inputs, result: outputs.append(result)
    )

    try:
        result = function()
    finally:
        handle.remove()

    require(
        len(outputs) == 1,
        "Unexpected representation capture",
    )

    return result, outputs[0]


def read_record(path, expected_id=None, expected_peaks=None):
    """Read a fitted twelve-lead TCG recording in canonical lead order."""

    with np.load(path, allow_pickle=False) as z:
        key = "ecg_id" if "ecg_id" in z else "record_id"
        ecg_id = int(z[key].item())

        require(
            expected_id is None or ecg_id == expected_id,
            "ECG identity mismatch",
        )

        names = [
            str(v).upper() for v in z["leads"]
        ]

        require(
            len(names) == len(set(names)) == 12,
            "Invalid lead inventory",
        )

        order = [
            names.index(lead.upper())
            for lead in atrial.LEADS
        ]

        components = (
            "components" if "components" in z
            else "component_names"
        )

        fields = (
            "fields" if "fields" in z
            else "field_names"
        )

        np.testing.assert_array_equal(
            z[components].astype(str), atrial.COMP
        )

        np.testing.assert_array_equal(
            z[fields].astype(str), atrial.FIELDS
        )

        if "sampling_hz" in z:
            require(
                float(z["sampling_hz"].item()) == 360,
                "Unexpected sampling frequency",
            )

        require(z["converged"].all(), "Nonconverged tensor")

        x = z["tensor"][order].astype(np.float64)
        baseline = z["baseline_mV"][order].astype(np.float64)
        peaks = z["qrs_samples"]

    if expected_peaks is not None:
        np.testing.assert_array_equal(peaks, expected_peaks)

    n = len(peaks)

    require(
        1 <= n <= 33
        and x.shape == (12, 10, 3, n)
        and baseline.shape == (12, n),
        "Invalid recording dimensions",
    )

    require(
        np.isfinite(x).all()
        and np.isfinite(baseline).all()
        and (x[:, :, 2] > 0).all(),
        "Invalid physical parameters",
    )

    return ecg_id, x, baseline, peaks


def measurements(record, stats):
    """Derive all physiological inputs from fitted beats and QRS anchors."""

    _, x, baseline, peaks = record

    raw = ac.encode_beats(
        np.ascontiguousarray(x.transpose(0, 3, 1, 2)),
        baseline,
    )

    center, scale = stats["morph"]

    morphology = np.clip(
        (raw - center) / scale, -10, 10
    ).astype(np.float32)

    physical = timing.temporal(peaks)
    observed = np.isfinite(physical)

    center, scale = stats["time"]

    time = np.concatenate(
        [
            np.where(
                observed,
                (physical - center) / scale,
                0.,
            ),
            observed,
        ],
        axis=1,
    ).astype(np.float32)

    rhythm = temporal.physical({
        "offsets": np.array([0, len(peaks)]),
        "ecg_id": np.array([0]),
        "feature_names": np.array(timing.NAMES),
        "physical": physical,
        "observed": observed,
    })[0]

    block = x.transpose(3, 0, 1, 2)

    p, full = atrial.decode(block, atrial.W)

    # Preserve the original U12-A measurement precision.
    afib = atrial.summarize(
        p,
        atrial.measure(p, full),
        physical[:, 0],
        observed[:, 0],
    ).astype(np.float32).astype(np.float64)

    times = atrial.T[
        (atrial.T >= -80) & (atrial.T <= 80)
    ]

    _, waveform = atrial.decode(block, times)

    qrs = waveform[..., times >= -60]

    reference = waveform[..., times < -60].mean(
        axis=-1, keepdims=True
    )

    beat = np.stack(
        [
            np.ptp(qrs, axis=-1),
            np.sqrt(
                np.mean((qrs - reference) ** 2, axis=-1)
            ),
        ],
        axis=-1,
    )

    median = np.median(
        beat.astype(stats["qrs_precision"]),
        axis=0,
    ).astype(stats["median_precision"])

    center, scale = stats["qrs"]

    qrs_features = (
        (np.arcsinh(median) - center) / scale
    ).astype(np.float32)

    require(
        np.isfinite(morphology).all()
        and np.isfinite(time).all()
        and np.isfinite(qrs_features).all(),
        "Invalid model inputs",
    )

    return morphology, time, qrs_features, afib, rhythm


def collate(rows):
    lengths = np.array([len(row[0]) for row in rows])

    pad = (
        np.arange(lengths.max())[None, :]
        >= lengths[:, None]
    )

    x = np.zeros((*pad.shape, 12, 40), np.float32)
    t = np.zeros((*pad.shape, 12), np.float32)

    for i, (morphology, time, *_) in enumerate(rows):
        x[i, :lengths[i]] = morphology
        t[i, :lengths[i]] = time

    physical = [
        np.stack(column)
        for column in list(zip(*rows))[2:]
    ]

    return tuple(
        torch.from_numpy(v)
        for v in (x, t, pad, *physical)
    )


class PhysiologicalTransformer:
    """One frozen joint encoder, fusion model and physiological branches."""

    def __init__(self, state, codes):
        self.codes = codes

        self.encoder = restore(
            ac.HierarchicalTransformer("H_physiological"),
            state["encoder"],
        )

        diagnostic = (
            state["fusion"]["diagnostic"]
            .reshape(-1)
            .numpy()
        )

        self.fusion = restore(
            fusion.architecture()(
                "category_gate", diagnostic
            ),
            state["fusion"],
        )

        self.qrs = restore(QRSAttention(), state["qrs"])
        self.afib = restore(AtrialAttention(), state["af"])

        self.stach = restore(
            temporal.architecture(torch)(),
            state["st"],
        )

        self.norm = state["norm"]

        self.mapping = [
            (codes.index(c), state["local"][c].index(c))
            for c in ("AFIB", "STACH")
        ]

        self.stage = state["staging"]
        self.clip = float(state["staging_clip"])

        require(
            self.clip > 0
            and np.isfinite(self.clip)
            and (self.stage["scale"] > 0).all(),
            "Invalid staging normalization",
        )

        parents = []
        acute = []

        for code in codes[NATIVE:]:
            parent, suffix = code.rsplit("_", 1)

            require(suffix in ("AC", "OLD"), code)

            parents.append(codes[:NATIVE].index(parent))
            acute.append(suffix == "AC")

        np.testing.assert_array_equal(
            self.stage["parents"].numpy(), parents
        )

        np.testing.assert_array_equal(
            self.stage["acute"].numpy(), acute
        )

    @torch.inference_mode()
    def __call__(self, x, time, pad, qrs, afib, stach):
        _, tokens = capture(
            self.encoder.norm,
            lambda: self.encoder(x, ~pad),
        )

        raw, hidden = capture(
            self.fusion.norm,
            lambda: self.fusion(tokens, time, pad),
        )

        delta = self.qrs(qrs).double()

        atrial_shift, _ = self.afib(
            condition(afib, *self.norm["AFIB"])
        )

        temporal_shift, _ = self.stach(
            condition(stach, *self.norm["STACH"])
        )

        # Only the designated local readout enters each native statement.
        for (global_i, local_i), values in zip(
            self.mapping,
            (atrial_shift, temporal_shift),
        ):
            delta[:, global_i] += values[:, local_i].double()

        native = torch.sigmoid(raw.double() + delta)

        s = self.stage
        parents = s["parents"]

        standardized = (
            hidden[:, parents].double() - s["center"]
        ) / s["scale"]

        stage = torch.sigmoid(
            nn.functional.linear(
                standardized.clamp(-self.clip, self.clip),
                s["projection.weight"],
                s["projection.bias"],
            )
        ).squeeze(-1)

        children = native[:, parents] * torch.where(
            s["acute"], stage, 1 - stage
        )

        require(
            ((children >= 0)
             & (children <= native[:, parents])).all(),
            "Hierarchical probability bounds",
        )

        result = torch.cat([native, children], dim=1)

        return (
            raw.numpy(),
            delta.numpy(),
            stage.numpy(),
            result.numpy(),
        )


class PhysiologicalEnsemble:
    """Three-member inference with hierarchical score composition."""

    def __init__(self, bundle):
        require(
            bundle["format"] == "tcg-u19-v1"
            and tuple(bundle["seeds"]) == SEEDS,
            "Invalid inference bundle",
        )

        self.codes = bundle["codes"]

        require(
            len(self.codes) == len(set(self.codes)) == EXPANDED,
            "Invalid statement vocabulary",
        )

        self.stats = {
            key: (
                tuple(a.numpy() for a in value)
                if isinstance(value, tuple)
                else value
            )
            for key, value in bundle["stats"].items()
        }

        self.members = [
            PhysiologicalTransformer(
                bundle["members"][seed], self.codes
            )
            for seed in SEEDS
        ]

        self.pairs = [
            (
                self.codes.index(code[:-3]),
                j,
                self.codes.index(code[:-3] + "_OLD"),
            )
            for j, code in enumerate(self.codes)
            if j >= NATIVE
            and code.endswith("_AC")
            and code[:-3] + "_OLD" in self.codes
        ]

        require(len(self.pairs) == 9, "Stage pair inventory")

    @classmethod
    def from_checkpoint(cls, path):
        return cls(load_checkpoint(Path(path)))

    def __call__(self, records):
        require(len(records) > 0, "Empty batch")

        batch = collate([
            measurements(record, self.stats)
            for record in records
        ])

        outputs = [model(*batch) for model in self.members]

        result = {
            name: np.stack(values)
            for name, values in zip(
                ("native_logits", "corrections", "acute", "members"),
                zip(*outputs),
            )
        }

        for name, value in result.items():
            require(
                np.isfinite(value).all(),
                f"Nonfinite {name}",
            )

        p = result["members"]

        require(
            p.shape == (3, len(records), EXPANDED)
            and ((p >= 0) & (p <= 1)).all(),
            "Invalid member probabilities",
        )

        for parent, acute, old in self.pairs:
            np.testing.assert_allclose(
                p[..., acute] + p[..., old],
                p[..., parent],
                atol=1e-12,
                rtol=0,
            )

        result["enhanced"] = p.mean(axis=0)

        return result
