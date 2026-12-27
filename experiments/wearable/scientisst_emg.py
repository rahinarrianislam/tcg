"""Evaluate whether EMG predicts ECG disagreement beyond motion."""

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = (
    Path.home()
    / "tcg-data/physionet/scientisst-move-biosignals"
)

OUT = (
    Path("results/scientisst_emg_v2")
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

FS = 500
WINDOW = 2500
BOOTSTRAPS = 10000


def edf(path, names):
    # Read calibrated EDF+ signals and individual record timestamps.
    with path.open("rb") as f:
        h = f.read(256)
        n = int(h[252:])
        duration = float(h[244:252])

        def field(width):
            return [
                f.read(width).decode("latin1").strip().lower()
                for _ in range(n)
            ]

        labels = field(16)
        field(80)
        units = field(8)

        lo, hi, d0, d1 = [
            np.array(field(8), float)
            for _ in range(4)
        ]

        field(80)
        size = np.array(field(8), int)

        f.seek(int(h[184:192]))

        data = np.fromfile(
            f, dtype="<i2"
        ).reshape(-1, int(size.sum()))

    if int(h[236:244]) not in (-1, len(data)):
        raise ValueError("Record count mismatch")

    indices = np.r_[0, size.cumsum()]

    def channel(i):
        return data[:, indices[i]:indices[i + 1]]

    clocks = []
    events = {}

    for row in channel(labels.index("edf annotations")):
        entries = row.tobytes().strip(b"\0").split(b"\0")

        clocks.append(
            float(entries[0].split(b"\x14")[0])
        )

        for entry in entries:
            parts = entry.split(b"\x14")

            for name in parts[1:]:
                if name.strip():
                    key = name.decode("utf8").strip().lower()

                    onset = float(
                        parts[0].split(b"\x15")[0]
                    )

                    events.setdefault(key, []).append(onset)

    recordings = []

    for name in names:
        i = labels.index(name)

        expected_unit = (
            "g" if name.startswith("acc") else "mv"
        )

        if (
            size[i] != round(duration * FS)
            or units[i] != expected_unit
        ):
            raise ValueError(
                f"Unexpected rate or unit for {name}"
            )

        if d1[i] <= d0[i]:
            raise ValueError("Invalid digital calibration")

        a = channel(i).astype(float)

        signal = (
            lo[i]
            + (a - d0[i])
            * (hi[i] - lo[i])
            / (d1[i] - d0[i])
        )

        recordings.append(signal)

    return (
        np.array(clocks),
        np.stack(recordings, axis=1),
        events,
    )


def windows(record, offset):
    # Exclude recording gaps instead of concatenating across them.
    timestamps, x, _ = record
    samples = x.shape[-1]

    starts = np.rint(
        (timestamps + offset) * FS
    ).astype(int)

    breaks = np.flatnonzero(
        np.diff(starts) != samples
    ) + 1

    result = {}

    for ids in np.split(
        np.arange(len(timestamps)), breaks
    ):
        a = starts[ids[0]]
        b = a + len(ids) * samples

        z = x[ids].transpose(
            1, 0, 2
        ).reshape(x.shape[1], -1)

        for s in range(
            a + (-a) % WINDOW,
            b - WINDOW + 1,
            WINDOW,
        ):
            if s in result:
                raise ValueError("Duplicate window timestamp")

            result[s] = z[:, s - a:s - a + WINDOW]

    return result


def band(x, low, high):
    sos = butter(
        3,
        [low, high],
        fs=FS,
        btype="bandpass",
        output="sos",
    )

    # Remove filter-edge samples before computing metrics.
    return sosfiltfilt(
        sos, x, axis=-1
    )[..., 250:-250]


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def extract(chest, arm):
    a = edf(
        chest,
        [
            "ecg:dry",
            "ecg:gel",
            "acc_chest:x",
            "acc_chest:y",
            "acc_chest:z",
        ],
    )

    b = edf(arm, ["emg"])

    # Estimate device offsets using shared activity annotations.
    offsets = [
        a[2][event][0] - b[2][event][0]
        for event in a[2].keys() & b[2].keys()
        if len(a[2][event]) == len(b[2][event]) == 1
    ]

    if len(offsets) < 2 or np.ptp(offsets) > 0.25:
        raise ValueError(
            f"Unverified clocks, shared offsets {offsets[:8]}"
        )

    lag = float(np.median(offsets))

    chest_windows = windows(a, 0)
    arm_windows = windows(b, lag)

    common = sorted(
        chest_windows.keys() & arm_windows.keys()
    )

    if not common:
        raise ValueError("No shared windows")

    x = np.stack([chest_windows[i] for i in common])
    e = np.stack([arm_windows[i][0] for i in common])

    dry, gel = band(
        x[:, :2], 0.5, 40
    ).transpose(1, 0, 2)

    motion = np.linalg.norm(
        rms(band(x[:, 2:], 0.5, 20)),
        axis=1,
    )

    emg = rms(band(e, 30, 200))

    # Identify flat signals without excluding high-motion windows.
    valid = (
        np.ptp(x[:, :2], axis=2) > 0.001
    ).all(axis=1)

    valid &= np.ptp(e, axis=1) > 0.001
    valid &= rms(dry) > 0.001
    valid &= rms(gel) > 0.001

    cosine = np.mean(
        dry * gel, axis=1
    ) / np.maximum(
        rms(dry) * rms(gel), 1e-12
    )

    return pd.DataFrame({
        "time_s": np.array(common) / FS,
        "valid": valid,
        "offset_s": lag,
        "anchors": len(offsets),
        "motion": motion,
        "emg": emg,
        "disagreement": 1000 * rms(dry - gel),
        "cosine": cosine,
        "reversed": 1000 * rms(dry + gel),
        "dry_rms_uV": 1000 * rms(dry),
        "gel_rms_uV": 1000 * rms(gel),
    })


def compare(df):
    rows = []

    print("\n=== LEAVE-ONE-PARTICIPANT-OUT ===")

    for pid in sorted(df.pid.unique()):
        train = df[df.pid != pid]
        test = df[df.pid == pid]

        if set(train.pid) & set(test.pid):
            raise RuntimeError("Participant leakage")

        row = {
            "pid": pid,
            "n": len(test),
        }

        configurations = [
            ("motion", ["motion"]),
            ("emg_only", ["emg"]),
            ("both", ["motion", "emg"]),
            ("shift", ["motion", "shifted"]),
        ]

        for label, columns in configurations:
            model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=10),
            )

            # Equalize each participant's total training weight.
            weights = 1 / train.groupby(
                "pid"
            ).pid.transform("size").to_numpy()

            weights = weights / weights.mean()

            model.fit(
                np.log1p(train[columns] * 1000),
                train.disagreement,
                standardscaler__sample_weight=weights,
                ridge__sample_weight=weights,
            )

            prediction = model.predict(
                np.log1p(test[columns] * 1000)
            )

            row[label] = np.mean(
                np.abs(prediction - test.disagreement)
            )

        rows.append(row)

    table = pd.DataFrame(rows)

    table["gain"] = table.motion - table.both
    table["vs_shift"] = table["shift"] - table.both

    table.to_csv(
        OUT / "held_out.csv",
        index=False,
    )

    print(table.round(4).to_string(index=False))

    print("\n=== PARTICIPANT-WEIGHTED MAE (uV) ===")

    print(
        table[
            ["motion", "emg_only", "both", "shift"]
        ].mean().round(5).to_string()
    )

    print("\n=== PAIRED PARTICIPANT BOOTSTRAP ===")
    print("Positive differences favor synchronized EMG.")

    rng = np.random.default_rng(42)

    differences = table[
        ["gain", "vs_shift"]
    ].to_numpy()

    indices = rng.integers(
        0, len(table),
        size=(BOOTSTRAPS, len(table)),
    )

    draws = differences[indices].mean(axis=1)

    results = []

    for j, label in enumerate(
        ["combined_vs_motion", "combined_vs_shifted"]
    ):
        d = differences[:, j]

        low, high = np.percentile(
            draws[:, j], [2.5, 97.5]
        )

        # Bonferroni-adjusted percentile intervals for two contrasts.
        adjusted_low, adjusted_high = np.percentile(
            draws[:, j], [1.25, 98.75]
        )

        results.append({
            "comparison": label,
            "participants": len(d),
            "mean_gain_uV": d.mean(),
            "lower_95": low,
            "upper_95": high,
            "adjusted_lower": adjusted_low,
            "adjusted_upper": adjusted_high,
            "participants_improved": int((d > 0).sum()),
            "adjusted_favors_EMG": bool(
                adjusted_low > 0
            ),
        })

    results = pd.DataFrame(results)

    results.to_csv(
        OUT / "paired_bootstrap.csv",
        index=False,
    )

    print(results.round(5).to_string(index=False))

    print(
        "Bootstrap intervals condition on the fitted LOSO models."
    )


def main():
    OUT.mkdir(parents=True, exist_ok=False)

    print("=== SCIENTISST-2: EMG AND ECG ARTIFACTS ===")
    print("Output:", OUT)

    files = sorted(
        ROOT.rglob("scientisst_chest.edf")
    )

    print("Chest files:", len(files))

    if not files:
        raise FileNotFoundError(ROOT)

    frames = []
    errors = []

    for i, path in enumerate(files, 1):
        pid = f"S{i:02d}"

        try:
            df = extract(
                path,
                path.with_name("scientisst_forearm.edf"),
            )

            df["pid"] = pid
            frames.append(df)

            print(
                pid,
                "| valid", int(df.valid.sum()),
                "/", len(df),
                "| offset", round(df.offset_s.iloc[0], 4),
                "| anchors", int(df.anchors.iloc[0]),
            )

        except Exception as exc:
            errors.append(
                (pid, type(exc).__name__, str(exc))
            )

            print("SKIP |", *errors[-1])

    pd.DataFrame(
        errors,
        columns=["pid", "type", "error"],
    ).to_csv(
        OUT / "exclusions.csv",
        index=False,
    )

    if not frames:
        raise RuntimeError(
            "No verified pairs. Inspect exclusions.csv."
        )

    df = pd.concat(frames, ignore_index=True)

    df.to_csv(
        OUT / "windows.csv",
        index=False,
    )

    d = df[df.valid].copy()

    print("\n=== SIGNAL QUALITY ===")
    print("Shared windows:", len(df))
    print("Valid windows:", len(d))
    print("Excluded windows:", len(df) - len(d))
    print("Participants:", d.pid.nunique())

    print("\n=== POLARITY AND AGREEMENT ===")

    agreement = d.groupby("pid")[
        [
            "disagreement",
            "reversed",
            "cosine",
            "dry_rms_uV",
            "gel_rms_uV",
        ]
    ].median()

    print(agreement.round(4).to_string())

    agreement.to_csv(
        OUT / "polarity_agreement.csv"
    )

    print(
        "Participants with lower reversed error:",
        int(
            (
                agreement.reversed
                < agreement.disagreement
            ).sum()
        ),
    )

    print("\n=== WITHIN-PARTICIPANT ASSOCIATIONS ===")

    associations = []

    for pid, group in d.groupby("pid"):
        associations.append({
            "pid": pid,
            "windows": len(group),
            "motion_vs_error": group.motion.corr(
                group.disagreement, method="spearman"
            ),
            "emg_vs_error": group.emg.corr(
                group.disagreement, method="spearman"
            ),
            "motion_vs_emg": group.motion.corr(
                group.emg, method="spearman"
            ),
        })

    associations = pd.DataFrame(associations)

    associations.to_csv(
        OUT / "associations.csv",
        index=False,
    )

    print(
        associations.round(4).to_string(index=False)
    )

    # Use identical windows for synchronized and delayed controls.
    lag = d[
        ["pid", "time_s", "emg"]
    ].rename(columns={"emg": "shifted"})

    lag["time_s"] += 60

    d = d.merge(
        lag,
        on=["pid", "time_s"],
        validate="one_to_one",
    )

    d = d[
        d.groupby("pid").pid.transform("size") >= 20
    ]

    print("\n=== MATCHED EVALUATION COHORT ===")
    print("Participants:", d.pid.nunique())
    print("Windows:", len(d))
    print("Negative control delay: 60 seconds")

    if d.pid.nunique() < 5:
        raise RuntimeError(
            "Too few participants for held-out evaluation."
        )

    compare(d)

    (OUT / "DONE.txt").write_text(
        f"Windows: {len(d)}\n"
        f"Participants: {d.pid.nunique()}\n"
    )

    print("\n=== FINAL VERIFICATION ===")
    print("Participants analyzed:", d.pid.nunique())
    print("Matched windows:", len(d))
    print("Participant bootstrap draws:", BOOTSTRAPS)
    print("Original recordings unchanged.")
    print("DONE |", OUT)


if __name__ == "__main__":
    main()
