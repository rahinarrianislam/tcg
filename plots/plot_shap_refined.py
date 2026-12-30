"""Generate refined visualizations of SHAP attributions."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import lightgbm as lgb
import numpy as np
import pandas as pd

from experiments.commercial_benchmarks import matched_multilabel as mm
from experiments.commercial_benchmarks import waveform_ablation as wa
from experiments.commercial_benchmarks.train_tensor_lgbm import build_feature_names

RUN = Path('results/matched_diagnostic_benchmark')
MODELS = RUN / "checkpoints/TCG_QRS_T"

DEST = Path("results/shap_tcg_v1")
OUT = Path("plots")

DEST.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = list(mm.CLASSES)
SEEDS = list(mm.SEEDS)
LEADS = ["II", "V1", "V5"]

COLORS = {
    "HYP": "#008FF5",
    "NORM": "#A05CE0",
    "STTC": "#FF0080",
    "CD": "#C46A00",
    "MI": "#009E60",
}

ORDER = ["HYP", "NORM", "STTC", "CD", "MI"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.linewidth": 0.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "#111111",
    "legend.frameon": False,
    "legend.fontsize": 8,
})

CACHE = DEST / "verified_shap.npz"

# Reconstruct exact feature identities and sampled waveform positions.
def feature_metadata(ecg_id):
    with np.load(f"tcg_tensor_{ecg_id}.npz") as z:
        names = build_feature_names(z)

    groups = []
    leads = []

    for stat_index, stat in enumerate(["med", "std"]):
        for lead_index, lead in enumerate(LEADS):
            base = stat_index * 90 + lead_index * 30

            for j in range(30):
                index = base + j

                if j < 6:
                    group = "P"
                elif j < 24:
                    group = "QRS"
                    time = wa.QRS_GRID[j-6]
                    names[index] = (
                        f"{lead} QRS {time:+.0f} ms ({stat})"
                    )
                else:
                    group = "T"
                    time = wa.T_GRID[j-24]
                    names[index] = (
                        f"{lead} T {time:+.0f} ms ({stat})"
                    )

                groups.append(group)
                leads.append(lead)

    for stat in ["med", "std"]:
        for lead in LEADS:
            groups.append("Baseline")
            leads.append(lead)

    groups.extend(["Rhythm"] * 5)
    leads.extend(["Global"] * 5)

    assert len(names) == len(groups) == len(leads) == 191

    return names, groups, leads


if not CACHE.exists():

    cohort, folds = mm.ml.load_cohort()

    targets, eligible = mm.ml.load_targets(
        cohort, folds
    )

    mm.verify_cohort(
        cohort, folds, targets, eligible
    )

    names, groups, leads = feature_metadata(
        int(cohort.ecg_id.iloc[0])
    )

    print("\nPreparing original TCG_QRS_T feature matrix...")

    data = wa.prepare(cohort)

    x = np.asarray(
        data["qrs_t"],
        dtype=np.float64
    )

    del data

    assert x.shape == (19228, 191)

    fingerprint = mm.digest_array(x)

    validation = folds == 9
    xv = x[validation]

    ids = cohort.ecg_id.to_numpy()[validation]
    patients = cohort.patient_id.to_numpy()[validation]

    y = targets[validation]
    valid = eligible[validation]

    values = np.zeros(
        (len(CLASSES), len(SEEDS), len(ids), 191),
        dtype=np.float64
    )

    biases = np.zeros(
        (len(CLASSES), len(SEEDS), len(ids))
    )

    for c, label in enumerate(CLASSES):
        for s, seed in enumerate(SEEDS):

            stem = MODELS / f"{label}_seed{seed}"

            with np.load(stem.with_suffix(".npz")) as z:
                np.testing.assert_array_equal(
                    z["ecg_id"], ids
                )

                np.testing.assert_array_equal(
                    z["patient_id"], patients
                )

                np.testing.assert_array_equal(
                    z["actual"], y[:, c]
                )

                np.testing.assert_array_equal(
                    z["eligible"], valid[:, c]
                )

                assert z["matrix_hash"].item() == fingerprint

                keep = z["keep"].astype(bool)
                expected = z["probabilities"].copy()

            booster = lgb.Booster(
                model_file=str(stem.with_suffix(".txt"))
            )

            features = xv[:, keep]

            predicted = booster.predict(
                features, num_threads=2
            )

            np.testing.assert_allclose(
                predicted,
                expected,
                atol=1e-8,
                rtol=1e-7
            )

            contributions = booster.predict(
                features,
                pred_contrib=True,
                num_threads=2
            )

            raw = booster.predict(
                features,
                raw_score=True,
                num_threads=2
            )

            # Verify exact additive reconstruction of model margins.
            np.testing.assert_allclose(
                contributions.sum(axis=1),
                raw,
                atol=1e-7,
                rtol=1e-7
            )

            values[c, s][:, keep] = contributions[:, :-1]
            biases[c, s] = contributions[:, -1]

            print(
                f"PASS | {label} | seed {seed} | "
                f"{keep.sum()} features | "
                f"prediction error="
                f"{np.max(np.abs(predicted-expected)):.2e}",
                flush=True
            )

    np.savez_compressed(
        CACHE,
        shap=values,
        bias=biases,
        x=xv,
        ecg_id=ids,
        patient_id=patients,
        actual=y,
        eligible=valid,
        classes=np.asarray(CLASSES),
        seeds=np.asarray(SEEDS),
        names=np.asarray(names),
        groups=np.asarray(groups),
        leads=np.asarray(leads),
        matrix_hash=fingerprint
    )

else:
    print("Loading previously verified SHAP extraction")


with np.load(CACHE) as z:
    values = z["shap"]
    x = z["x"]
    valid = z["eligible"]
    names = z["names"]
    groups = z["groups"]
    leads = z["leads"]
    patients = z["patient_id"]


# Weight each patient equally within the eligible class cohort.
def patient_weights(selected):
    p = patients[selected]

    _, inverse, counts = np.unique(
        p,
        return_inverse=True,
        return_counts=True
    )

    w = 1.0 / counts[inverse]

    return w / w.sum()


# Mean absolute SHAP across patients and seeds.
importance = np.zeros((5, 191))
seed_importance = np.zeros((5, 5, 191))

for c, label in enumerate(CLASSES):
    selected = valid[:, c].astype(bool)
    w = patient_weights(selected)

    for s in range(len(SEEDS)):
        seed_importance[c, s] = (
            np.abs(values[c, s, selected]) * w[:, None]
        ).sum(axis=0)

    importance[c] = seed_importance[c].mean(axis=0)


# Export the complete feature-level attribution table.
rows = []

for c, label in enumerate(CLASSES):
    for j, name in enumerate(names):
        rows.append({
            "class": label,
            "feature": name,
            "group": groups[j],
            "lead": leads[j],
            "mean_absolute_SHAP": importance[c, j],
            "between_seed_SD": seed_importance[c, :, j].std(ddof=1)
        })

pd.DataFrame(rows).to_csv(
    DEST / "feature_importance.csv",
    index=False
)

ranking = importance.sum(axis=0).argsort()[-20:]


# Shorten parameter labels without changing their identities.
def display_name(name):
    return (
        str(name)
        .replace("_weight_mV_", " amplitude ")
        .replace("_midpoint_ms_", " midpoint ")
        .replace("_spread_ms_", " spread ")
        .replace("_baseline_mV_", " baseline ")
        .replace("_", " ")
        .replace("(med)", "(median)")
        .replace("(std)", "(SD)")
    )


def clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


# Integrated explainability figure.
fig = plt.figure(
    figsize=(12, 8),
    layout="constrained"
)

gs = fig.add_gridspec(
    2, 2,
    width_ratios=[1.2, 1],
    height_ratios=[1, 1]
)

# Panel A: original-style stacked SHAP importance.
ax = fig.add_subplot(gs[:, 0])

left = np.zeros(len(ranking))

for label in ORDER:
    c = CLASSES.index(label)
    v = importance[c, ranking]

    ax.barh(
        np.arange(len(ranking)),
        v,
        left=left,
        color=COLORS[label],
        height=0.77,
        label=label,
        linewidth=0
    )

    left += v

ax.set_yticks(
    range(len(ranking)),
    [display_name(names[j]) for j in ranking]
)

ax.set_xlabel("Sum of class-wise mean |SHAP| (raw score)")
ax.set_title(
    r"$\bf{a}$  Global feature importance",
    loc="left"
)

ax.legend(
    loc="lower right",
    title="Diagnostic class"
)

clean(ax)


# Panel B: HYP attribution direction and feature values.
ax = fig.add_subplot(gs[0, 1])

c = CLASSES.index("HYP")
selected = valid[:, c].astype(bool)

# Signed attribution averaged across the five seed models.
signed = values[c].mean(axis=0)[selected]
features = x[selected]

top = importance[c].argsort()[-8:]

cmap = LinearSegmentedColormap.from_list(
    "shap_feature_values",
    ["#008FF5", "#F4F4F4", "#FF0080"]
)

rng = np.random.default_rng(42)

for i, j in enumerate(top):
    feature = features[:, j]
    phi = signed[:, j]

    finite = np.isfinite(feature)

    ranks = (
        pd.Series(feature[finite])
        .rank(pct=True)
        .to_numpy()
    )

    # Density-aware vertical stacking within attribution bins.
    bins = np.linspace(
        phi.min()-1e-9,
        phi.max()+1e-9,
        55
    )

    assignments = np.digitize(phi, bins)
    jitter = np.zeros(len(phi))

    for b in np.unique(assignments):
        idx = np.flatnonzero(assignments == b)
        rng.shuffle(idx)

        offsets = np.zeros(len(idx))

        if len(idx) > 1:
            offsets = np.linspace(-0.27, 0.27, len(idx))

        jitter[idx] = offsets

    ax.scatter(
        phi[finite],
        i+jitter[finite],
        c=ranks,
        cmap=cmap,
        vmin=0,
        vmax=1,
        s=5,
        alpha=0.65,
        linewidth=0,
        rasterized=True
    )

    ax.scatter(
        phi[~finite],
        i+jitter[~finite],
        color="#999999",
        s=5,
        alpha=0.6,
        linewidth=0
    )

ax.axvline(
    0,
    color="#777777",
    linewidth=0.7,
    linestyle="--"
)

ax.set_yticks(
    range(len(top)),
    [display_name(names[j]) for j in top],
    fontsize=8
)

ax.set_xlabel("Mean signed SHAP (raw score)")
ax.set_title(
    r"$\bf{b}$  Hypertrophy attribution distributions",
    loc="left"
)

clean(ax)

sm = plt.cm.ScalarMappable(
    cmap=cmap,
    norm=plt.Normalize(0, 1)
)

bar = fig.colorbar(
    sm,
    ax=ax,
    shrink=0.75,
    ticks=[0, 1]
)

bar.set_ticklabels(["Low", "High"])
bar.set_label("Feature value percentile")


# Panel C: attribution share by physiological feature group.
ax = fig.add_subplot(gs[1, 1])

GROUPS = ["P", "QRS", "T", "Baseline", "Rhythm"]

PALETTE = [
    "#9DBBD7",
    "#082746",
    "#B16B32",
    "#A0A0A0",
    "#D8D8D8"
]

shares = np.stack([
    importance[:, groups == group].sum(axis=1)
    for group in GROUPS
], axis=1)

shares /= shares.sum(axis=1, keepdims=True)

left = np.zeros(len(CLASSES))

for j, group in enumerate(GROUPS):
    v = shares[:, j] * 100

    ax.barh(
        np.arange(len(CLASSES)),
        v,
        left=left,
        color=PALETTE[j],
        height=0.65,
        label=group
    )

    for i, width in enumerate(v):
        if width >= 10:
            ax.text(
                left[i]+width/2,
                i,
                f"{width:.0f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if group in ["QRS", "T"]
                else "#111111"
            )

    left += v

ax.set_yticks(range(5), CLASSES)
ax.invert_yaxis()
ax.set_xlim(0, 100)

ax.set_xlabel("Share of total absolute attribution (%)")
ax.set_title(
    r"$\bf{c}$  Physiological feature groups",
    loc="left"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.20),
    ncol=5,
    columnspacing=0.8,
    handlelength=1.1
)

clean(ax)

for ext in ["pdf", "svg", "png"]:
    fig.savefig(
        OUT / f"tcg_shap_explainability.{ext}",
        bbox_inches="tight",
        pad_inches=0.08
    )

plt.close(fig)

print("\n=== TOP 20 GLOBAL FEATURES ===")

for j in ranking[::-1]:
    print(
        f"{display_name(names[j]):45s} "
        f"{importance[:, j].sum():.6f}"
    )

print("\n=== PHYSIOLOGICAL ATTRIBUTION SHARE (%) ===")

print(
    pd.DataFrame(
        shares * 100,
        index=CLASSES,
        columns=GROUPS
    ).round(2).to_string()
)

print("\nDONE | SHAP extraction and figure generation")
