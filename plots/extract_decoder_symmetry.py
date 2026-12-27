"""Extract decoder symmetry analysis results."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))

import numpy as np
from scipy.special import expit

from experiments.decoder_geometry.geometry import (
    read, decode, T
)

from experiments.decoder_geometry.model import (
    tokens, prepare, run
)

from experiments.commercial.train_multilabel_tcg import (
    load_cohort, load_targets
)

ROOT = Path(
    "results/geometry_v1/b276069d8419961c1845"
)

OUT = Path("results/ac11_exact_symmetry")
OUT.mkdir(parents=True, exist_ok=True)

cohort, folds = load_cohort()
y, eligible = load_targets(cohort, folds)

ids = cohort.ecg_id.to_numpy()
val = folds == 9

with np.load(ROOT / "validation.npz") as z:
    reference = z["predictions"]
    classes = z["classes"]

    np.testing.assert_array_equal(
        z["ecg_id"], ids[val]
    )

    np.testing.assert_array_equal(
        z["y"], y[val]
    )

assert len(ids) == 19228
assert val.sum() == 2146

original = []
transformed = []
allowed = []
examples = []

def symmetry(x):

    # Exchange the two T-wave components and reverse their signed amplitudes.
    alt = x.copy()

    alt[..., 8, :] = x[..., 9, :]
    alt[..., 9, :] = x[..., 8, :]

    alt[..., 8:10, 0] *= -1

    return alt

print("=== RECOVERING ORIGINAL TOKENS ===")

for i, ecg_id in enumerate(ids):

    with np.load(f"tcg_tensor_{ecg_id}.npz") as z:

        x = read(z)
        baseline = z["baseline_mV"].T

        original.append(tokens(x))

        if val[i]:

            alt = symmetry(x)

            a = np.concatenate([
                x.reshape(*x.shape[:2], 30),
                baseline[..., None]
            ], axis=-1)

            b = np.concatenate([
                alt.reshape(*alt.shape[:2], 30),
                baseline[..., None]
            ], axis=-1)

            np.testing.assert_allclose(
                decode(a),
                decode(b),
                atol=1e-12,
                rtol=0
            )

            transformed.append(tokens(alt))

            # Preserve the selected representative beat.
            from experiments.decoder_geometry.geometry import basis

            u = basis(x, T[::6]) * x[..., 0, None]
            v = u.sum(-2)

            beat = np.mean(
                (v-np.median(v, axis=0))**2,
                axis=(1, 2)
            ).argmin()

            allowed.append(
                (
                    np.abs(
                        alt[beat, :, 8:10, 0]
                    ) <= 6 + 1e-8
                ).all()
            )

            examples.append((
                a[beat],
                b[beat]
            ))

    if (i+1) % 2000 == 0:
        print(
            f"Prepared {i+1}/{len(ids)}",
            flush=True
        )

original = np.asarray(original)
transformed = np.asarray(transformed)
allowed = np.asarray(allowed)

encode = prepare(original, folds <= 7)

before = []
after = []

print("\n=== CHECKPOINT INFERENCE ===")

for kind, name in enumerate([
    "control", "AC8", "AC9"
]):

    models = []

    for seed in range(42, 47):

        with np.load(
            ROOT / f"{name}_{seed}.npz"
        ) as z:

            models.append([
                z[f"arr_{j}"]
                for j in range(8)
            ])

    x0, b0 = encode(
        original[val], kind != 0
    )

    x1, b1 = encode(
        transformed, kind != 0
    )

    p = np.mean([
        expit(run(P, x0, b0)[0])
        for P in models
    ], axis=0)

    q = np.mean([
        expit(run(P, x1, b1)[0])
        for P in models
    ], axis=0)

    np.testing.assert_allclose(
        p,
        reference[kind],
        atol=1e-10,
        rtol=0
    )

    before.append(p)
    after.append(q)

    print(
        f"PASS | {name}: "
        "original predictions reproduced"
    )

before = np.asarray(before)
after = np.asarray(after)

params_original = np.asarray([
    a for a, b in examples
])

params_transformed = np.asarray([
    b for a, b in examples
])

print("\n=== SYMMETRY VERIFICATION ===")

print(
    "Maximum waveform difference (mV):",
    np.max(np.abs(
        decode(params_original)
        - decode(params_transformed)
    ))
)

print(
    "Amplitude-screened ECGs:",
    allowed.sum()
)

for i, name in enumerate([
    "control", "AC8", "AC9"
]):

    p = before[i, allowed]
    q = after[i, allowed]

    delta = np.abs(q-p)
    flips = (p >= .5) != (q >= .5)

    print(f"\n{name}")
    print("Mean change:", delta.mean())
    print("Maximum change:", delta.max())
    print("Decision flips:", flips.sum())
    print(
        "ECGs with flips:",
        flips.any(axis=1).sum()
    )

np.savez_compressed(
    OUT / "symmetry_candidates.npz",
    ecg_id=ids[val],
    classes=classes,
    original_probabilities=before,
    transformed_probabilities=after,
    amplitude_screen=allowed,
    original_parameters=params_original,
    transformed_parameters=params_transformed,
    actual=y[val],
    eligible=eligible[val],
    time_ms=T
)

print(
    "\nSAVED |",
    OUT / "symmetry_candidates.npz"
)
