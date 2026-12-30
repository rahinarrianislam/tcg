"""U10-B1: statement-specific morphology and timing fusion."""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.representation import u10a2_unified as a
from experiments.representation import u10a34_analysis as stats
from reproducibility.provenance import run

ROOT = a.ROOT
RESULTS = ROOT / "results"

A2 = RESULTS / "u10a2_train_v1/20261229_013605_952720"
A3 = RESULTS / "u10a3_paired_v1/20261229_014643_345346"
A4 = RESULTS / "u10a4_recovery_v1/20261229_014643_345240"

DOC = ROOT / "experiments/representation/protocols/U10B1.md"
PRIOR = ROOT / "experiments/representation/protocols/U10A34-results.md"

ARMS = (
    "separate",
    "static_gate",
    "dynamic_gate",
    "category_gate",
)

SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def routing_statistics(out):
    """Derive category routing from paired original bootstrap draws."""
    with np.load(A3 / "bootstrap.npz", allow_pickle=False) as z:
        draws = z["draws"].astype(float)
        point = z["point"].astype(float)
        arms = list(z["arms"].astype(str))
        groups = list(z["groups"].astype(str))
        metrics = list(z["metrics"].astype(str))
        codes = z["codes"].astype(str)

    require(len(draws) == 5000, "Bootstrap draw count")
    require(len(codes) == 35, "Supported vocabulary")

    i = arms.index("dual_original")
    all_j = groups.index("all")
    diag_j = groups.index("diagnostic")

    vocab = pd.read_csv(
        a.TARGET / "vocabulary.csv",
        keep_default_na=False,
    ).set_index("code")

    diagnostic = (
        vocab.loc[codes, "diagnostic"]
        .astype(str).str.lower().isin(["true", "1"])
    )

    require(diagnostic.sum() == 19, "Diagnostic support")

    fraction = diagnostic.sum() / len(codes)

    # Routing replaces diagnostic dual scores with morphology.
    def derived(x):
        overall = x[..., i, all_j, :]
        diagnostic_delta = x[..., i, diag_j, :]

        return np.stack([
            overall - fraction * diagnostic_delta,
            -fraction * diagnostic_delta,
        ], axis=-2)

    original = derived(point)
    bootstrap = derived(draws)

    require(bootstrap.shape == (5000, 2, 2), "Derived dimensions")
    require(np.isfinite(bootstrap).all(), "Nonfinite draws")

    table = pd.read_csv(A3 / "paired.csv")
    table = table[
        (table.arm == "dual_original")
        & (table.group == "all")
    ].set_index("metric")

    # Independently reproduce the routed point estimates.
    frame = pd.read_csv(
        A2 / "statement_metrics.csv",
        keep_default_na=False,
    )

    for j, metric in enumerate(metrics):
        pivot = frame.pivot(
            index="code", columns="arm", values=metric
        ).loc[codes]

        routed = np.where(
            diagnostic.to_numpy(),
            pivot.morphology.to_numpy(),
            pivot.dual_original.to_numpy(),
        )

        np.testing.assert_allclose(
            routed.mean() - pivot.morphology.mean(),
            original[0, j],
            atol=1e-10,
        )

        np.testing.assert_allclose(
            routed.mean() - pivot.dual_original.mean(),
            original[1, j],
            atol=1e-10,
        )

    se = bootstrap.std(0, ddof=1)
    require((se > 0).all(), "Degenerate routing contrast")

    maximum = np.max(
        np.abs((bootstrap-original)/se).reshape(len(draws), -1),
        axis=1,
    )
    critical = np.quantile(maximum, .95, method="higher")

    rows = []

    for k, ref in enumerate(["morphology", "dual_original"]):
        for j, metric in enumerate(metrics):
            base = float(
                table.loc[
                    metric,
                    "reference_value" if k == 0 else "candidate_value",
                ]
            )
            delta = original[k, j]

            rows.append(dict(
                reference=ref,
                metric=metric,
                reference_value=base,
                routed_value=base + delta,
                difference=delta,
                adjusted_lower=delta-critical*se[k, j],
                adjusted_upper=delta+critical*se[k, j],
            ))

    result = pd.DataFrame(rows)
    result.to_csv(out / "routing_intervals.csv", index=False)

    np.savez_compressed(
        out / "routing_bootstrap.npz",
        draws=bootstrap,
        point=original,
        critical=critical,
    )

    print("=== U10-B1S | ROUTING STATISTICS ===")
    print(result.round(6).to_string(index=False))
    print("PASS | Exact routing identity")
    print("PASS | Original 5,000 patient bootstrap draws reused")


def architecture():
    import torch
    from torch import nn

    Base = a.architecture()

    class Fusion(Base):
        def __init__(self, arm, diagnostic):
            super().__init__()
            self.arm = arm

            self.register_buffer(
                "diagnostic",
                torch.as_tensor(
                    np.array(diagnostic, copy=True),
                    dtype=torch.bool,
                ).reshape(1, 71, 1),
            )

            if arm in ("static_gate", "dynamic_gate"):
                self.gate_bias = nn.Parameter(
                    torch.zeros(1, 71, 1)
                )

            if arm == "dynamic_gate":
                self.gate_context = nn.Linear(96, 1, bias=False)
                nn.init.zeros_(self.gate_context.weight)

        def forward(self, m, t, pad, return_gate=False):
            # Preserve modality-specific attention normalization.
            morphology = self.morph_norm(m) + self.lead

            t = t.masked_fill(pad.unsqueeze(-1), 0)
            temporal = self.time_projection(t)
            temporal = temporal + self.position[:, :t.shape[1]]
            temporal = self.temporal(
                temporal, src_key_padding_mask=pad
            )

            q = self.query.expand(len(m), -1, -1)

            hm, _ = self.attention(
                q, morphology, morphology,
                need_weights=False,
            )

            ht, _ = self.attention(
                q, temporal, temporal,
                key_padding_mask=pad,
                need_weights=False,
            )

            if self.arm == "separate":
                gate = torch.full_like(hm[..., :1], .5)

            elif self.arm == "static_gate":
                gate = torch.sigmoid(
                    self.gate_bias
                ).expand(len(m), -1, -1)

            elif self.arm == "dynamic_gate":
                context = torch.cat([hm, ht], dim=-1)
                gate = torch.sigmoid(
                    self.gate_bias + self.gate_context(context)
                )

            elif self.arm == "category_gate":
                gate = (
                    (~self.diagnostic).to(hm.dtype) * .5
                ).expand(len(m), -1, -1)

            else:
                raise ValueError(self.arm)

            fused = (1.-gate)*hm + gate*ht
            h = self.norm(q + fused)
            logits = (h*self.weight).sum(-1) + self.bias

            if return_gate:
                return logits, gate.squeeze(-1)

            return logits

    return Fusion


def checks():
    import torch

    Fusion = architecture()
    diagnostic = np.arange(71) < 44

    torch.manual_seed(SEED)
    m = torch.randn(4, 12, 48)
    t = torch.randn(4, 33, 12)
    pad = (
        torch.arange(33)[None, :]
        >= torch.tensor([[1], [7], [12], [33]])
    )

    reference = None

    for arm in ARMS:
        torch.manual_seed(SEED)
        model = Fusion(arm, diagnostic)
        model.eval()

        z, g = model(m, t, pad, True)

        require(z.shape == (4, 71), "Logit shape")
        require(g.shape == (4, 71), "Gate shape")
        require(torch.isfinite(z).all().item(), "Invalid output")

        altered = t.clone()
        altered[pad] = 1e6

        torch.testing.assert_close(
            z, model(m, altered, pad),
            rtol=1e-5, atol=1e-6,
        )

        if arm == "separate":
            reference = z.detach().clone()

        if arm in ("static_gate", "dynamic_gate"):
            torch.testing.assert_close(
                z, reference, rtol=1e-5, atol=1e-6
            )

        if arm == "category_gate":
            z2 = model(m, t * 20, pad)

            torch.testing.assert_close(
                z[:, :44], z2[:, :44],
                rtol=1e-5, atol=1e-6,
            )

            require(
                (g[:, :44] == 0).all().item(),
                "Diagnostic gate isolation",
            )

        z.square().mean().backward()

        for name, p in model.named_parameters():
            require(p.grad is not None, f"Missing gradient {name}")
            require(
                torch.isfinite(p.grad).all().item(),
                f"Nonfinite gradient {name}",
            )

        if arm in ("static_gate", "dynamic_gate"):
            require(
                model.gate_bias.grad.abs().sum().item() > 0,
                "Missing gate gradient",
            )

        if arm == "dynamic_gate":
            require(
                model.gate_context.weight.grad.abs().sum().item() > 0,
                "Missing context gradient",
            )

        print(
            "PASS |", arm,
            "parameters", sum(p.numel() for p in model.parameters())
        )

    print("PASS | Padding isolation and gate initialization")
    print("PASS | Diagnostic timing isolation")
    print("PASS | All finite gradients")


def predict(model, d, temporal, device, original=False):
    import torch

    model.eval()
    predictions = []
    gates = []

    with torch.no_grad():
        for start in range(0, len(d["dev"]), a.BATCH):
            idx = d["dev"][start:start+a.BATCH]
            m, t, pad = a.batch(d, temporal, idx, device)

            if original:
                logits = model(m, t, pad, "dual_original")
            else:
                logits, gate = model(m, t, pad, True)
                gates.append(gate.cpu().numpy())

            predictions.append(logits.cpu().numpy())

    z = np.concatenate(predictions)
    require(np.isfinite(z).all(), "Invalid predictions")

    if original:
        return z

    g = np.concatenate(gates)
    require(np.isfinite(g).all(), "Invalid gates")
    require(((g >= 0) & (g <= 1)).all(), "Gate range")

    return z, g



def load_original_control(path):
    """Restricted restoration of the pinned local U10-A2 checkpoint."""
    import hashlib
    import io
    import torch
    from numpy._core.multiarray import scalar

    expected = (
        "6b68c7baabe1ef49066a2c564760cb95"
        "f4d267d425bbd9b504d845f314cf0391"
    )

    payload = Path(path).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()

    require(actual == expected, "Pinned checkpoint SHA256 mismatch")

    print("PASS | Pinned checkpoint SHA256")

    globals_found = set(
        torch.serialization.get_unsafe_globals_in_checkpoint(
            io.BytesIO(payload)
        )
    )

    print("Checkpoint globals:", sorted(globals_found))

    permitted_names = {
        "numpy._core.multiarray.scalar",
        "numpy.core.multiarray.scalar",
        "numpy.dtype",
        "numpy.str_",
        "numpy.float32",
        "numpy.float64",
        "numpy.int32",
        "numpy.int64",
    }

    require(
        globals_found <= permitted_names,
        f"Unexpected globals: {globals_found - permitted_names}",
    )

    allowed = [
        scalar,
        np.dtype,
        np.str_,
        np.float32,
        np.float64,
        np.int32,
        np.int64,
        type(np.dtype("U1")),
        type(np.dtype("float32")),
        type(np.dtype("float64")),
        type(np.dtype("int32")),
        type(np.dtype("int64")),
    ]

    if "numpy.core.multiarray.scalar" in globals_found:
        allowed.append(
            (scalar, "numpy.core.multiarray.scalar")
        )

    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(
            io.BytesIO(payload),
            map_location="cpu",
            weights_only=True,
        )

    require(isinstance(checkpoint, dict), "Checkpoint type")
    require("state_dict" in checkpoint, "Missing state dictionary")
    require(checkpoint["arm"] == "dual_original", "Wrong arm")
    require(int(checkpoint["seed"]) == 42, "Wrong seed")

    require(
        checkpoint["morphology_sha256"] == a.MORPH_HASH,
        "Morphology fingerprint mismatch",
    )

    require(
        checkpoint["timing_sha256"] == a.TIMING_HASH,
        "Timing fingerprint mismatch",
    )

    for name, value in checkpoint["state_dict"].items():
        require(torch.is_tensor(value), f"Invalid tensor {name}")

        if value.is_floating_point():
            require(
                torch.isfinite(value).all().item(),
                f"Nonfinite tensor {name}",
            )

    print("PASS | Restricted checkpoint restoration")
    print("PASS | Input fingerprints and parameter integrity")

    return checkpoint

def verify_control(d, temporal, device):
    import torch

    checkpoint = load_original_control(A2 / "dual_original_seed42.pt")

    require(checkpoint["arm"] == "dual_original", "Control arm")
    require(checkpoint["seed"] == SEED, "Control seed")

    np.testing.assert_array_equal(
        np.asarray(checkpoint["codes"], dtype=str),
        d["codes"],
    )

    model = a.architecture()()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(device)

    z = predict(model, d, temporal, device, original=True)

    with np.load(
        A2 / "dual_original_development.npz",
        allow_pickle=False,
    ) as archive:
        np.testing.assert_array_equal(
            archive["ecg_id"], d["ids"][d["dev"]]
        )
        expected = archive["logits"]

    error = np.max(np.abs(z-expected))

    np.testing.assert_allclose(
        z, expected, rtol=2e-4, atol=2e-4
    )

    print("PASS | Original U10-A2 dual logits", "max_error", error)
    del model


def summarize(frame, d, supported):
    rows = []

    for arm in frame.arm.unique():
        f = (
            frame[frame.arm == arm]
            .set_index("code")
            .loc[d["codes"]]
        )

        for name, selected in (
            ("all71", np.ones(71, dtype=bool)),
            ("supported35", supported),
        ):
            for group, membership in d["groups"].items():
                keep = selected & membership
                sub = f.loc[keep]

                rows.append(dict(
                    arm=arm,
                    cohort=name,
                    group=group,
                    statements=len(sub),
                    AUROC=sub.AUROC.mean(),
                    AP=sub.AP.mean(),
                ))

    return pd.DataFrame(rows)


def train(out):
    import torch
    from torch import nn

    checks()

    d = a.load_data(True)
    d["codes"] = np.asarray(d["codes"], dtype=str)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("=== U10-B1 | SEPARATE MODALITY ATTENTION ===")
    print("Device:", device, "Seed:", SEED)

    temporal = a.conditioned(d, "dual_original")

    verify_control(d, temporal, device)

    support = pd.read_csv(
        A3 / "inferential_support.csv",
        keep_default_na=False,
    ).set_index("code").loc[d["codes"]]

    supported = (
        support["included"].astype(str)
        .str.lower().isin(["true", "1"]).to_numpy()
    )

    require(supported.sum() == 35, "Supported statement count")

    original = pd.read_csv(
        A2 / "statement_metrics.csv",
        keep_default_na=False,
    )

    original = original[
        original.arm.isin(["morphology", "dual_original"])
    ].copy()

    require(len(original) == 142, "Original control metrics")

    frames = [original]
    history = []
    gate_rows = []

    train_idx = d["train"]
    dev = d["dev"]

    positive = d["y"][train_idx].sum(0)
    weights = np.clip(
        (len(train_idx)-positive)/positive, 1, 25
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.as_tensor(
            weights, dtype=torch.float32, device=device
        )
    )

    Fusion = architecture()

    torch.manual_seed(SEED)
    initial = a.architecture()().state_dict()

    for arm in ARMS:
        print("\n=== ARM |", arm, "===")

        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED + 1000)

        model = Fusion(arm, d["groups"]["diagnostic"])

        for key, value in initial.items():
            require(
                torch.equal(value, model.state_dict()[key]),
                f"Common initialization changed: {key}",
            )

        model = model.to(device)

        # Reset dropout RNG after arm-specific construction.
        torch.manual_seed(SEED + 2000)
        if device.type == "mps":
            torch.mps.manual_seed(SEED + 2000)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=5e-4,
            weight_decay=.01,
        )

        for epoch in range(1, a.EPOCHS + 1):
            start = time.monotonic()
            model.train()
            order = rng.permutation(train_idx)
            total = 0.

            for k in range(0, len(order), a.BATCH):
                idx = order[k:k+a.BATCH]
                m, t, pad = a.batch(d, temporal, idx, device)

                target = torch.from_numpy(d["y"][idx]).to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(m, t, pad)
                loss = criterion(logits, target)

                require(
                    torch.isfinite(loss).item(),
                    "Nonfinite training loss",
                )

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.,
                    error_if_nonfinite=True,
                )

                optimizer.step()
                total += loss.item()*len(idx)

            elapsed = time.monotonic()-start
            mean = total/len(order)

            history.append(dict(
                arm=arm, epoch=epoch,
                loss=mean, seconds=elapsed,
            ))

            print(
                f"{arm} epoch={epoch}/{a.EPOCHS} "
                f"loss={mean:.6f} seconds={elapsed:.1f}",
                flush=True,
            )

        z, gates = predict(model, d, temporal, device)

        rows, _ = a.metrics(d, z, arm)
        frames.append(rows)

        torch.save({
            "state_dict": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },
            "arm": arm,
            "seed": SEED,
            "codes": d["codes"].tolist(),
            "morphology_sha256": a.MORPH_HASH,
            "timing_sha256": a.TIMING_HASH,
            "positive_weight": weights.tolist(),
        }, out / f"{arm}_seed42.pt")

        np.savez_compressed(
            out / f"{arm}_development.npz",
            ecg_id=d["ids"][dev],
            patient_id=d["patient"][dev],
            target=d["y"][dev],
            codes=np.asarray(d["codes"], dtype=np.str_),
            logits=z,
            timing_gate=gates,
        )

        # Verify that all archived arrays are pickle-free.
        with np.load(
            out / f"{arm}_development.npz",
            allow_pickle=False,
        ) as archive:
            for key in archive.files:
                require(
                    not archive[key].dtype.hasobject,
                    f"Object array {key}",
                )

            np.testing.assert_array_equal(
                archive["codes"], d["codes"]
            )
            np.testing.assert_array_equal(archive["logits"], z)

        for j, code in enumerate(d["codes"]):
            gate_rows.append(dict(
                arm=arm,
                code=code,
                diagnostic=bool(d["groups"]["diagnostic"][j]),
                rhythm=bool(d["groups"]["rhythm"][j]),
                form=bool(d["groups"]["form"][j]),
                mean=float(gates[:, j].mean()),
                std=float(gates[:, j].std()),
                p05=float(np.quantile(gates[:, j], .05)),
                p95=float(np.quantile(gates[:, j], .95)),
            ))

        combined = pd.concat(frames, ignore_index=True)
        summary = summarize(combined, d, supported)

        combined.to_csv(out / "statement_metrics.csv", index=False)
        summary.to_csv(out / "macro.csv", index=False)

        pd.DataFrame(history).to_csv(
            out / "training.csv", index=False
        )
        pd.DataFrame(gate_rows).to_csv(
            out / "gate_summary.csv", index=False
        )

        print(
            summary[
                (summary.arm == arm)
                & (summary.cohort == "supported35")
            ].round(6).to_string(index=False)
        )
        print("SAVED |", arm)

        del model, optimizer

        if device.type == "mps":
            torch.mps.empty_cache()

    require(len(combined) == 426, "Incomplete results")

    for cohort in ("all71", "supported35"):
        print(f"\n=== U10-B1 | {cohort} ===")

        subset = summary[summary.cohort == cohort]

        for metric in ("AUROC", "AP"):
            print("\n", metric)
            print(
                subset.pivot(
                    index="arm",
                    columns="group",
                    values=metric,
                ).round(6).to_string()
            )

    focus = [
        "1AVB", "CRBBB", "CLBBB", "IVCD",
        "ALMI", "ASMI", "IMI", "ILMI",
        "LVH", "LAO/LAE", "RVH", "RAO/RAE",
        "AFIB", "AFLT", "PACE", "PAC", "PVC",
        "SARRH", "SBRAD", "STACH", "SR",
    ]

    print("\n=== FOCUSED STATEMENTS | AP ===")
    print(
        combined[combined.code.isin(focus)].pivot(
            index="code", columns="arm", values="AP"
        ).round(5).to_string()
    )

    gate_frame = pd.DataFrame(gate_rows)

    print("\n=== LEARNED TIMING GATES ===")
    print(
        gate_frame[
            gate_frame.code.isin(focus)
            & gate_frame.arm.isin(["static_gate", "dynamic_gate"])
        ].pivot(
            index="code", columns="arm", values="mean"
        ).round(5).to_string()
    )

    print("\n=== DYNAMIC GATE VARIABILITY ===")

    dynamic = gate_frame[gate_frame.arm == "dynamic_gate"]

    print(
        dynamic.nlargest(12, "std")[
            ["code", "mean", "std", "p05", "p95"]
        ].round(5).to_string(index=False)
    )

    print("PASS | Original shared-attention control reproduced")
    print("PASS | Four new fusion arms completed")
    print("PASS | All 71 native statements retained")
    print("PASS | Pickle-free prediction archives")
    print("PASS | No fold-9/10 or external evaluation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True,
        choices=["check", "train", "statistics"],
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.stage == "check":
        checks()
        stats.load()
        print("PASS | U10-B1 preflight")
        return

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)

        if args.stage == "train":
            train(args.out)
        else:
            routing_statistics(args.out)

        print("DONE |", args.out)
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    name = (
        "u10b1_fusion_v1"
        if args.stage == "train"
        else "u10b1s_routing_v1"
    )

    out = RESULTS / name / stamp

    inputs = [
        DOC,
        PRIOR,
        ROOT / "experiments/representation/u10a2_unified.py",
        ROOT / "experiments/representation/u10a34_analysis.py",
        A2 / "statement_metrics.csv",
        A3 / "inferential_support.csv",
    ]

    if args.stage == "train":
        inputs.extend([
            *a.inputs(),
            A2 / "dual_original_seed42.pt",
            A2 / "dual_original_development.npz",
        ])
    else:
        inputs.extend([
            a.TARGET / "vocabulary.csv",
            A3 / "bootstrap.npz",
            A3 / "paired.csv",
        ])

    print("RUN:", out, flush=True)

    record = run(
        ROOT,
        [
            sys.executable, "-B", "-u", "-m",
            "experiments.representation.u10b1_fusion",
            "--stage", args.stage,
            "--out", str(out),
        ],
        inputs=inputs,
        outputs=[out],
        manifest_dir=RESULTS / "_provenance" / name,
        seeds=[SEED] if args.stage == "train" else [],
    )

    require(record["status"] == "completed", record["status"])


if __name__ == "__main__":
    main()
