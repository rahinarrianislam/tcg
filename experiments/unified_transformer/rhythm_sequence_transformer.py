"""Matched sequence and ranking experiments for six rhythm statements."""

import json
import subprocess
import tempfile
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from scipy.special import expit

from experiments.unified_transformer import beat_variability as u
from experiments.unified_transformer import beat_variability_inference as c
from experiments.unified_transformer import physiological_inference as m
from experiments.unified_transformer import verify_physiological_inference as v
from experiments.unified_transformer import physiological_benchmark as bench

ROOT = u.ROOT
OUT = ROOT / "results/rhythm_sequence_transformer/v1"

SEEDS = (44, 45, 46)

CODES = (
    "PAC", "PACE", "SARRH",
    "SBRAD", "AFIB", "STACH",
)

ARMS = (
    "baseline",
    "summary_bce",
    "ordered_bce",
    "summary_rank",
    "shuffled_rank",
    "ordered_rank",
)

COMPARATORS = (
    "GE_features",
    "Glasgow_features",
    "ECGDeli_features",
)

EPOCHS = 18
BATCH = 192
MAX_BEATS = 33
DRAWS = 10000


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class RhythmHead(nn.Module):
    """Statement-query attention over aligned physical beat tokens."""

    def __init__(self):
        super().__init__()

        self.beat = nn.Linear(28, 48)
        self.context = nn.Linear(137, 48)

        self.position = nn.Parameter(
            torch.randn(1, MAX_BEATS+1, 48)*.02
        )

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=48,
                nhead=4,
                dim_feedforward=96,
                dropout=.10,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(2)
        ])

        self.query = nn.Parameter(
            torch.randn(1, len(CODES), 48)*.05
        )

        self.attention = nn.MultiheadAttention(
            48, 4, batch_first=True
        )

        self.norm = nn.LayerNorm(48)

        self.weight = nn.Parameter(
            torch.zeros(len(CODES), 48)
        )

        self.bias = nn.Parameter(
            torch.zeros(len(CODES))
        )

    def forward(self, x, context, valid):
        pad = torch.cat([
            torch.zeros(
                (len(x), 1),
                dtype=torch.bool,
                device=x.device,
            ),
            ~valid,
        ], dim=1)

        h = torch.cat([
            self.context(context)[:, None],
            self.beat(x),
        ], dim=1)

        h = h + self.position[:, :h.shape[1]]

        for block in self.blocks:
            h = block(
                h,
                src_key_padding_mask=pad,
            )

        a, _ = self.attention(
            self.query.expand(len(x), -1, -1),
            h, h,
            key_padding_mask=pad,
            need_weights=False,
        )

        return (
            self.norm(a)*self.weight
        ).sum(-1) + self.bias


def rank_loss(logits, target, weight):
    """Pairwise ranking against high-scoring training negatives."""

    terms = []

    for j in range(logits.shape[1]):
        p = torch.where(target[:, j])[0]
        n = torch.where(~target[:, j])[0]

        if not len(p) or not len(n):
            continue

        hard = n[
            torch.topk(
                logits[n, j],
                min(24, len(n)),
            ).indices
        ]

        w = weight[p, None]*weight[hard][None, :]

        pair = nn.functional.softplus(
            logits[hard, j][None, :]
            - logits[p, j][:, None]
        )

        terms.append(
            (w*pair).sum()/w.sum()
        )

    if not terms:
        return logits.sum()*0

    return torch.stack(terms).mean()


def selftest():
    torch.manual_seed(21)

    x = torch.randn(16, MAX_BEATS, 28)
    context = torch.randn(16, 137)

    valid = (
        torch.arange(MAX_BEATS)[None, :]
        < torch.randint(4, MAX_BEATS+1, (16, 1))
    )

    net = RhythmHead().eval()

    with torch.no_grad():
        require(
            torch.count_nonzero(
                net(x, context, valid)
            ).item() == 0,
            "Initial residual is not zero",
        )

        net.weight.normal_()

        altered = x.clone()
        altered[~valid] = torch.randn_like(
            altered[~valid]
        )*100

        torch.testing.assert_close(
            net(x, context, valid),
            net(altered, context, valid),
            atol=3e-5,
            rtol=1e-5,
        )

    net.train()

    target = torch.rand(16, len(CODES)) < .3
    logits = net(x, context, valid)

    loss = (
        nn.functional.binary_cross_entropy_with_logits(
            logits, target.float()
        )
        + .1*rank_loss(
            logits, target, torch.ones(16)
        )
    )

    require(
        torch.isfinite(loss).item(),
        "Synthetic objective",
    )

    loss.backward()

    require(
        all(
            p.grad is None
            or torch.isfinite(p.grad).all()
            for p in net.parameters()
        ),
        "Synthetic gradients",
    )

    print("PASS | Zero-initialized residual")
    print("PASS | Padding isolation")
    print("PASS | Hard-negative ranking gradients")


def normalizer(x):
    center = np.median(x, axis=0)

    scale = (
        np.quantile(x, .75, axis=0)
        - np.quantile(x, .25, axis=0)
    )

    scale = np.where(
        scale > 1e-8,
        scale,
        np.std(x, axis=0),
    )

    return center, np.where(scale > 1e-8, scale, 1.)


def prepare(hashes):

    (
        frame, ids, patient, fold,
        train, dev, tr, de,
        eligible, codes, target,
        summaries, _, _,
    ) = u.prepare(hashes)

    cols = np.array([
        list(codes).index(code)
        for code in CODES
    ])

    q = u.read(c.QRS, hashes)

    require(
        hashes[c.QRS] == c.QRS_SHA,
        "Historical QRS checksum",
    )

    order = v.align(q["ecg_id"], ids)

    np.testing.assert_array_equal(
        q["fold"][order], fold
    )

    np.testing.assert_array_equal(
        q["features"].astype(str),
        ["QRS_span_mV", "QRS_rms_mV"],
    )

    counts = np.diff(q["offsets"])[order]

    np.testing.assert_array_equal(
        counts, frame.beats.to_numpy()
    )

    timing = u.read(u.TIMING, hashes)
    ti = v.align(timing["ecg_id"], ids)

    np.testing.assert_array_equal(
        timing["patient_id"][ti], patient
    )

    np.testing.assert_array_equal(
        timing["fold"][ti], fold
    )

    require(
        len(q["values_mV"]) == 197012,
        "Physical beat inventory",
    )

    n = len(ids)

    valid = (
        np.arange(MAX_BEATS)[None, :]
        < counts[:, None]
    )

    x = np.zeros(
        (n, MAX_BEATS, 28),
        dtype=np.float32,
    )

    median = np.zeros((n, 24), dtype=np.float64)

    rhythm_summary = np.zeros(
        (n, 5), dtype=np.float64
    )

    print("\n=== ALIGNED MORPHOLOGY AND RR TOKENS ===")

    for i in range(n):
        j = order[i]
        a, b = q["offsets"][j:j+2]

        k = ti[i]
        ta, tb = timing["offsets"][k:k+2]

        peaks = q["qrs_samples"][a:b]

        np.testing.assert_array_equal(
            peaks,
            timing["qrs_samples"][ta:tb],
        )

        if not eligible[i]:
            continue

        values = q["values_mV"][a:b].astype(
            np.float64
        ).reshape(-1, 24)

        count = len(values)

        require(
            np.isfinite(values).all()
            and count == counts[i],
            "Physical beat dimensions",
        )

        x[i, :count, :24] = np.arcsinh(values/.1)

        median[i] = np.arcsinh(
            np.median(values, axis=0)/.1
        )

        rr = np.diff(peaks.astype(np.int64))/360.

        require(
            (rr > 0).all(),
            "Nonpositive RR interval",
        )

        mid = np.median(rr)

        relative = np.log(rr/mid)

        # Previous and following relative intervals.
        x[i, 1:count, 24] = relative
        x[i, :count-1, 25] = relative

        # Explicit observation masks.
        x[i, 1:count, 26] = 1
        x[i, :count-1, 27] = 1

        rhythm_summary[i] = [
            np.log(mid),
            np.std(rr)/mid,
            np.sqrt(np.mean(np.diff(rr)**2))/mid,
            np.min(rr)/mid,
            np.mean(rr < .8*mid),
        ]

    train_mask = np.zeros(n, dtype=bool)
    train_mask[tr] = True

    train_beats = valid & train_mask[:, None]

    center, scale = normalizer(
        x[train_beats, :24]
    )

    rr_values = x[tr, :, 24:26]
    rr_observed = x[tr, :, 26:28].astype(bool)

    rr_scale = max(
        .1,
        float(rr_values[rr_observed].std()),
    )

    usable = valid & eligible[:, None]

    x[usable, :24] = np.clip(
        (x[usable, :24]-center)/scale,
        -10, 10,
    )

    x[:, :, 24:26] = np.clip(
        x[:, :, 24:26]/rr_scale,
        -10, 10,
    )

    median = np.clip(
        (median-center)/scale,
        -10, 10,
    ).astype(np.float32)

    cs, ss = normalizer(rhythm_summary[tr])

    rhythm_summary = np.clip(
        (rhythm_summary-cs)/ss,
        -10, 10,
    )

    context = np.concatenate([
        summaries.reshape(n, -1),
        rhythm_summary,
    ], axis=1).astype(np.float32)

    require(
        context.shape == (n, 137),
        "Global context dimensions",
    )

    neutral = x.copy()

    neutral[:, :, :24] = median[:, None, :]
    neutral[:, :, 24:26] = 0

    neutral[~valid] = 0
    x[~valid] = 0

    require(
        np.isfinite(x).all()
        and np.isfinite(context).all(),
        "Sequence normalization",
    )

    print("PASS | All physical beat anchors aligned")
    print("PASS | Training-only beat and RR normalization")
    print("PASS | Explicit interval observation masks")

    normalization = {
        "physical_center": torch.from_numpy(center),
        "physical_scale": torch.from_numpy(scale),
        "rr_scale": float(rr_scale),
        "context_center": torch.from_numpy(cs),
        "context_scale": torch.from_numpy(ss),
    }

    return (
        frame, ids, patient, fold,
        tr, de, dev, eligible,
        codes, cols, target,
        x, neutral, context, valid,
        q, order, normalization,
    )


def replay_base(
    frame, ids, cols, dev, q, order, hashes
):
    proof_path = c.OUT/"manifest.json"
    hashes[proof_path] = v.digest(proof_path)

    proof = json.loads(proof_path.read_text())

    base = c.OUT/"physiological_model.pt"
    hashes[base] = v.digest(base)

    require(
        hashes[base]
        == proof["outputs_sha256"][base.name],
        "Verified physiological checkpoint",
    )

    archive = c.OUT/"predictions.npz"

    reference = u.read(archive, hashes)

    require(
        hashes[archive]
        == proof["outputs_sha256"][archive.name],
        "Verified U20 predictions",
    )

    engine = m.PhysiologicalEnsemble.from_checkpoint(
        base
    )

    require(
        list(engine.codes)
        == reference["codes"].astype(str).tolist(),
        "Integrated vocabulary",
    )

    logits = np.empty(
        (3, len(ids), len(cols)),
        dtype=np.float64,
    )

    print("\n=== FROZEN MEMBER-LOGIT REPLAY ===")

    with torch.inference_mode():
        for start in range(0, len(ids), 24):
            records = []

            for i in range(
                start, min(start+24, len(ids))
            ):
                row = frame.iloc[i]

                path = ROOT/Path(
                    row.archive
                ).expanduser()

                require(
                    v.digest(path) == row.sha256,
                    f"Tensor checksum: {ids[i]}",
                )

                j = order[i]
                a, b = q["offsets"][j:j+2]

                records.append(
                    c.read_record(
                        path,
                        ids[i],
                        q["qrs_samples"][a:b],
                    )
                )

            result = engine(records)

            corrected = (
                np.asarray(
                    result["native_logits"],
                    dtype=np.float64,
                )
                + np.asarray(
                    result["corrections"],
                    dtype=np.float64,
                )
            )

            end = start+len(records)

            logits[:, start:end] = corrected[:, :, cols]

            if end % 1200 == 0 or end == len(ids):
                print(
                    f"Replayed {end}/{len(ids)}",
                    flush=True,
                )

    ri = v.align(reference["ecg_id"], ids[dev])

    members = reference["member_probabilities"][:, ri]

    np.testing.assert_allclose(
        expit(logits[:, dev]),
        members[:, :, cols],
        atol=5e-6, rtol=0,
    )

    require(
        np.isfinite(logits).all(),
        "Frozen logits",
    )

    print("PASS | U20 reference rhythm scores reproduced")

    return logits, reference, ri


def shuffled_view(x, valid, eligible, seed):
    rng = np.random.default_rng(seed+20000)

    out = x.copy()

    for i in np.flatnonzero(eligible):
        n = int(valid[i].sum())

        permutation = rng.permutation(n)

        np.testing.assert_array_equal(
            np.sort(permutation), np.arange(n)
        )

        out[i, :n] = x[i, permutation]

    np.testing.assert_array_equal(
        out[~valid], x[~valid]
    )

    return out


def train_head(
    x, context, valid, base,
    y, patient, tr, de, seed, ranking,
):
    torch.manual_seed(seed)

    net = RhythmHead()

    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=1e-3,
        weight_decay=.01,
    )

    xx = torch.from_numpy(x[tr])
    cc = torch.from_numpy(context[tr])
    vv = torch.from_numpy(valid[tr])

    bb = torch.as_tensor(
        base[tr],
        dtype=torch.float32,
    )

    yy = torch.from_numpy(y[tr].astype(bool))

    _, group, count = np.unique(
        patient[tr],
        return_inverse=True,
        return_counts=True,
    )

    weight = 1./count[group]

    ww = torch.as_tensor(
        weight/weight.mean(),
        dtype=torch.float32,
    )

    prevalence = (
        (ww[:, None]*yy.float()).sum(0)
        / ww.sum()
    )

    require(
        bool(
            ((prevalence > 0)
             & (prevalence < 1)).all()
        ),
        "Training statement support",
    )

    positive_weight = torch.sqrt(
        (1-prevalence)/prevalence
    ).clamp(max=8.)

    generator = torch.Generator().manual_seed(
        seed+1000
    )

    for epoch in range(EPOCHS):
        net.train()

        total = 0.

        for j in torch.randperm(
            len(tr),
            generator=generator,
        ).split(BATCH):

            optimizer.zero_grad(set_to_none=True)

            delta = net(xx[j], cc[j], vv[j])

            logits = bb[j]+delta

            bce = (
                nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    yy[j].float(),
                    pos_weight=positive_weight,
                    reduction="none",
                )
            )

            loss = (
                (ww[j, None]*bce).mean()
                + .002*delta.square().mean()
            )

            if ranking:
                loss = loss + .1*rank_loss(
                    logits, yy[j], ww[j]
                )

            require(
                torch.isfinite(loss).item(),
                "Nonfinite objective",
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                net.parameters(),
                1.,
                error_if_nonfinite=True,
            )

            optimizer.step()

            total += loss.item()*len(j)

        if (epoch+1) % 6 == 0:
            print(
                f"epoch {epoch+1}/{EPOCHS} "
                f"loss {total/len(tr):.6f}",
                flush=True,
            )

    net.eval()

    with torch.inference_mode():
        output = np.concatenate([
            net(
                torch.from_numpy(x[j]),
                torch.from_numpy(context[j]),
                torch.from_numpy(valid[j]),
            ).numpy()
            for j in np.array_split(
                de,
                max(1, (len(de)+BATCH-1)//BATCH),
            )
        ])

    require(np.isfinite(output).all(), "Residual scores")

    restored = RhythmHead().eval()
    restored.load_state_dict(net.state_dict(), strict=True)

    j = de[:24]

    with torch.inference_mode():
        args = (
            torch.from_numpy(x[j]),
            torch.from_numpy(context[j]),
            torch.from_numpy(valid[j]),
        )

        torch.testing.assert_close(
            net(*args), restored(*args),
            atol=0, rtol=0,
        )

    return net.state_dict(), output


def evaluate(
    scores, target, ids, patients,
    codes, cols, eligible, support,
    out, hashes,
):
    rows = []

    native = np.arange(92) < 71
    evaluable = target.any(0) & (~target).any(0)
    supported = np.r_[support, np.zeros(21, bool)]

    for arm, score in zip(ARMS, scores):
        metric = bench.metrics(target, score)

        for scope, mask in (
            ("supported35", supported),
            ("native71", native),
            ("evaluable83", evaluable),
            ("rhythm6", np.isin(np.arange(92), cols)),
        ):
            auc, ap = metric[mask].mean(0)

            rows.append((arm, scope, auc, ap))

    macro = pd.DataFrame(
        rows,
        columns=["system", "scope", "AUROC", "AP"],
    )

    macro.to_csv(out/"macro.csv", index=False)

    print("\n=== FULL DEVELOPMENT PERFORMANCE ===")
    print(macro.round(6).to_string(index=False))

    common = u.read(
        u.BENCHMARK/"matched_predictions.npz",
        hashes,
    )

    j = v.align(ids, common["ecg_id"])

    np.testing.assert_array_equal(
        common["patient_id"], patients[j]
    )

    np.testing.assert_array_equal(
        common["target"], target[j, :71]
    )

    keep = eligible[j]
    ix = j[keep]

    require(
        len(ix) == 2165
        and len(np.unique(patients[ix])) == 1876,
        "Matched morphology cohort",
    )

    y = target[ix][:, cols]

    values = {
        arm: scores[a][ix][:, cols]
        for a, arm in enumerate(ARMS)
    }

    systems = common["systems"].astype(str).tolist()

    for name in COMPARATORS:
        values[name] = common["probabilities"][
            systems.index(name), keep
        ][:, cols]

    names = list(values)

    point = np.stack([
        bench.metrics(y, values[name])
        for name in names
    ])

    records = []

    for i, name in enumerate(names):
        for j, code in enumerate(CODES):
            records.append((
                name, code,
                int(y[:, j].sum()),
                point[i, j, 0],
                point[i, j, 1],
            ))

    table = pd.DataFrame(
        records,
        columns=[
            "system", "code", "positives",
            "AUROC", "AP",
        ],
    )

    table.to_csv(
        out/"matched_rhythm_metrics.csv",
        index=False,
    )

    print("\n=== MATCHED SIX-STATEMENT AP ===")

    print(
        table.pivot(
            index="code",
            columns="system",
            values="AP",
        ).round(6).to_string()
    )

    print("\n=== MATCHED RHYTHM MACRO ===")

    print(
        table.groupby("system")[["AUROC", "AP"]]
        .mean()
        .sort_values("AP", ascending=False)
        .round(6).to_string()
    )

    contrasts = [
        ("ordered_rank", "baseline"),
        ("ordered_rank", "summary_rank"),
        ("ordered_rank", "ordered_bce"),
        ("ordered_rank", "shuffled_rank"),
        ("ordered_bce", "baseline"),
        ("ordered_bce", "summary_bce"),
        ("summary_rank", "summary_bce"),
        *[
            ("ordered_rank", name)
            for name in COMPARATORS
        ],
    ]

    left = np.array([
        names.index(a) for a, _ in contrasts
    ])

    right = np.array([
        names.index(b) for _, b in contrasts
    ])

    labels = [
        f"{a}-{b}" for a, b in contrasts
    ]

    _, patient = np.unique(
        patients[ix],
        return_inverse=True,
    )

    n = patient.max()+1

    plans = [
        [
            bench.plan(
                y[:, j],
                values[name][:, j],
                patient,
            )
            for j in range(len(CODES))
        ]
        for name in names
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

    print("PASS | Weighted metric equivalence")

    rng = np.random.default_rng(20270122)

    draws = []
    accepted = rejected = 0

    while accepted < DRAWS:
        w = bench.weights(
            rng, n,
            min(64, DRAWS-accepted),
        )

        values_b = np.stack([
            np.stack([
                bench.weighted(plan, w)
                for plan in system
            ], axis=1)
            for system in plans
        ], axis=1)

        good = np.isfinite(
            values_b
        ).all(axis=(1, 2, 3))

        rejected += int((~good).sum())

        values_b = values_b[good]

        draws.append(
            values_b[:, left]
            - values_b[:, right]
        )

        accepted += len(values_b)

        require(
            rejected < DRAWS,
            "Bootstrap support",
        )

        if accepted % 1024 == 0 or accepted == DRAWS:
            print(
                f"Bootstrap {accepted}/{DRAWS}",
                flush=True,
            )

    draws = np.concatenate(draws)

    difference = point[left]-point[right]

    print("\n=== SIMULTANEOUS MACRO CONTRASTS ===")

    bench.intervals(
        difference.mean(1),
        draws.mean(2),
        labels,
        ("AUROC", "AP"),
        out/"macro_intervals",
    )

    print("\n=== SIMULTANEOUS STATEMENT AP CONTRASTS ===")

    bench.intervals(
        difference[:, :, 1],
        draws[:, :, :, 1],
        labels,
        CODES,
        out/"statement_AP_intervals",
    )

    np.savez_compressed(
        out/"matched_predictions.npz",
        ecg_id=ids[ix],
        patient_id=patients[ix],
        codes=np.asarray(CODES),
        target=y,
        systems=np.asarray(names),
        probabilities=np.stack([
            values[name] for name in names
        ]),
    )

    print("Rejected bootstrap draws:", rejected)


def run(out, hashes):
    (
        frame, ids, patient, fold,
        tr, de, dev, eligible,
        codes, cols, target,
        x, neutral, context, valid,
        q, order, normalization,
    ) = prepare(hashes)

    logits, ref, ri = replay_base(
        frame, ids, cols, dev, q, order, hashes
    )

    expanded = ref["codes"].astype(str)

    np.testing.assert_array_equal(
        expanded[:71], codes
    )

    np.testing.assert_array_equal(
        ref["patient_id"][ri], patient[dev]
    )

    np.testing.assert_array_equal(
        ref["target"][ri, :71], target[dev]
    )

    np.testing.assert_array_equal(
        ref["eligible"][ri], eligible[dev]
    )

    historical = u.read(
        u.OUT/"predictions.npz",
        hashes,
    )

    support = historical["supported_native"].astype(bool)

    np.testing.assert_array_equal(
        historical["codes"].astype(str), expanded
    )

    require(
        support.sum() == 35
        and support[cols].all(),
        "Supported rhythm policy",
    )

    y = target[:, cols]

    print("\n=== TRAINING LABEL SUPPORT ===")

    for j, code in enumerate(CODES):
        print(
            code,
            "training:", int(y[tr, j].sum()),
            "development:", int(y[de, j].sum()),
        )

    base = ref["probabilities"][ri]
    members = ref["member_probabilities"][:, ri]

    member_scores = np.repeat(
        members[:, :, cols][None],
        len(ARMS),
        axis=0,
    )

    dev_pos = v.align(ids[dev], ids[de])

    states = {}

    print("\n=== FIFTEEN MATCHED TRAINING RUNS ===")
    print(
        "Trainable parameters:",
        sum(p.numel() for p in RhythmHead().parameters()),
    )

    for s, seed in enumerate(SEEDS):
        states[seed] = {}

        shuffled = shuffled_view(
            x, valid, eligible, seed
        )

        for arm in ARMS[1:]:
            print(f"\nSEED {seed} | {arm}", flush=True)

            data = (
                neutral if arm.startswith("summary")
                else shuffled if arm.startswith("shuffled")
                else x
            )

            state, shift = train_head(
                data, context, valid,
                logits[s], y, patient,
                tr, de, seed,
                ranking=arm.endswith("rank"),
            )

            states[seed][arm] = state

            member_scores[
                ARMS.index(arm), s, dev_pos
            ] = expit(
                logits[s, de]+shift.astype(np.float64)
            )

        del shuffled

    scores = np.repeat(
        base[None],
        len(ARMS),
        axis=0,
    )

    for a in range(1, len(ARMS)):
        scores[a][np.ix_(dev_pos, cols)] = (
            member_scores[a][:, dev_pos].mean(0)
        )

    untouched = ~np.isin(
        np.arange(92), cols
    )

    require(
        untouched.sum() == 86
        and untouched[list(expanded).index("PVC")],
        "PVC isolation",
    )

    np.testing.assert_array_equal(
        scores[:, :, untouched],
        np.broadcast_to(
            base[None, :, untouched],
            scores[:, :, untouched].shape,
        ),
    )

    excluded = ~eligible[dev]

    np.testing.assert_array_equal(
        scores[:, excluded],
        np.broadcast_to(
            base[None, excluded],
            scores[:, excluded].shape,
        ),
    )

    require(
        np.isfinite(scores).all()
        and ((scores >= 0) & (scores <= 1)).all(),
        "Candidate probability range",
    )

    print("PASS | PVC and other 85 outputs unchanged")

    torch.save({
        "format": "tcg-rhythm-sequence-v1",
        "seeds": list(SEEDS),
        "codes": list(CODES),
        "base_sha256": hashes[c.OUT/"physiological_model.pt"],
        "normalization": normalization,
        "states": states,
        "epochs": EPOCHS,
        "max_beats": MAX_BEATS,
    }, out/"heads.pt")

    np.savez_compressed(
        out/"frozen_rhythm_logits.npz",
        ecg_id=ids,
        patient_id=patient,
        fold=fold,
        codes=np.asarray(CODES),
        seeds=np.asarray(SEEDS),
        logits=logits,
        target=y,
        eligible=eligible,
    )

    np.savez_compressed(
        out/"predictions.npz",
        ecg_id=ids[dev],
        patient_id=patient[dev],
        codes=expanded,
        target=ref["target"][ri],
        supported_native=support,
        eligible=eligible[dev],
        arms=np.asarray(ARMS),
        seeds=np.asarray(SEEDS),
        member_rhythm_probabilities=member_scores,
        probabilities=scores,
    )

    evaluate(
        scores,
        ref["target"][ri].astype(bool),
        ids[dev],
        patient[dev],
        expanded,
        cols,
        eligible[dev],
        support,
        out,
        hashes,
    )


def main():
    torch.set_num_threads(2)

    selftest()

    if "--selftest" in sys.argv:
        return

    require(
        not OUT.exists(),
        f"Existing output preserved: {OUT}",
    )

    hashes = {}

    for name in (
        __file__,
        u.__file__,
        c.__file__,
        m.__file__,
        v.__file__,
        bench.__file__,
    ):
        path = Path(name).resolve()
        hashes[path] = v.digest(path)

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=OUT.parent
    ) as temporary:
        work = Path(temporary)/"v1"
        work.mkdir()

        run(work, hashes)

        require(
            all(
                v.digest(path) == sha
                for path, sha in hashes.items()
            ),
            "Original artifacts changed",
        )

        manifest = {
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                text=True,
            ).strip(),
            "torch": str(torch.__version__),
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "batch": BATCH,
            "statements": list(CODES),
            "primary_endpoint": "Matched six-statement macro AP",
            "scope":
                "Exploratory development experiment; "
                "fixed 18-epoch schedule; U20 remains frozen",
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

        require(not OUT.exists(), "Output already exists")

        work.rename(OUT)

    print("\nPASS | Fifteen matched Transformer heads")
    print("PASS | All 92 statement outputs")
    print("PASS | Patient-clustered simultaneous statistics")
    print("PASS | Original U20 architecture unchanged")
    print("PASS | No fold-9/10 waveform access")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
