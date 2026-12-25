"""Plot measured and reconstructed beat classification errors."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

classes = ["CD", "HYP", "MI", "NORM", "STTC"]
out = Path("plots")

data = pd.read_csv(
    "ge_mapping_audit/fold10_weighted_paired_beats.csv"
)

assert len(data) == 2158
assert data.ecg_id.is_unique
assert data.patient_id.nunique() == 1877

actual = data.actual.to_numpy()
assert np.isin(actual, classes).all()

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6.5), layout="constrained"
)

for ax, method, title, expected in zip(
    axes,
    ["measured", "reconstructed"],
    ["Measured beats", "Reconstructed beats"],
    [1540, 1525],
):
    pred = data[method].to_numpy()
    assert np.isin(pred, classes).all()
    # Check the historical count before attaching a model name to a panel.
    assert (actual == pred).sum() == expected

    cm = confusion_matrix(actual, pred, labels=classes)

    # Normalize each row by its actual class size
    pct = 100 * cm / cm.sum(axis=1, keepdims=True)

    image = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)

    # Show the raw count alongside the within-class percentage.
    for i, j in np.ndindex(cm.shape):
        ax.text(
            j, i, f"{cm[i, j]}\n({pct[i, j]:.1f}%)",
            ha="center", va="center",
            color="white" if pct[i, j] > 55 else "#172536",
            fontsize=11,
        )

    ax.set_xticks(range(5), classes)
    ax.set_yticks(range(5), classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Reference class")

    accuracy = (actual == pred).mean()
    balanced = balanced_accuracy_score(actual, pred)

    ax.set_title(
        f"{title}\nAccuracy {accuracy:.2%}  |  "
        f"Balanced accuracy {balanced:.2%}",
        fontsize=13, pad=14,
    )

    print(f"\n=== {title} ===")
    print(classification_report(
        actual, pred, labels=classes,
        digits=4, zero_division=0
    ))

fig.colorbar(image, ax=axes, shrink=0.8, label="Row percentage (%)")
fig.suptitle(
    "PTB-XL · Fold 10 CNN classification\n"
    "2,158 ECGs from 1,877 held-out patients",
    fontsize=16,
)

fig.savefig(
    out / "cnn_confusion_matrices.png",
    dpi=300, bbox_inches="tight"
)
fig.savefig(
    out / "cnn_confusion_matrices.pdf",
    bbox_inches="tight"
)
plt.close(fig)
