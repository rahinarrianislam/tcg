"""Compare measured and reconstructed V1 median beats."""

# Run from the repo root with python -m plots.plot_v1_reconstruction.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.cnn_vote_comparison import LEADS, fit, model, paired_beats


def main():
    records = pd.read_csv(model.DATA / "ptbxl_database.csv", index_col="ecg_id")
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6), sharey="col", layout="constrained"
    )

    for row, ecg in enumerate((2543, 12863)):
        with np.load(f"tcg_tensor_{ecg}.npz") as saved:
            fs = float(saved["sampling_hz"].item())

        path = model.DATA / records.at[ecg, "filename_hr"]
        measured, rebuilt = paired_beats(ecg, path)[:, LEADS.index("V1")]
        # Align zero with the saved QRS sample on both views.
        ms = (np.arange(len(measured)) - fit.PRE) * 1000 / fs

        for col, title in enumerate(("Full beat", "T-wave detail")):
            ax = axes[row, col]
            keep = (ms >= 150) & (ms <= 350) if col else slice(None)
            ax.plot(ms[keep], measured[keep], label="Measured")
            ax.plot(ms[keep], rebuilt[keep], "--", label="Reconstructed")
            ax.set_title(f"ECG {ecg} · {title}")
            ax.set_ylabel("V1 (mV)")
            ax.grid(alpha=0.2)
            if row:
                ax.set_xlabel("Time from saved QRS marker (ms)")

    axes[0, 0].legend()
    fig.suptitle("PTB-XL · Measured and reconstructed median beats")
    fig.savefig("plots/v1_median_reconstruction.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
