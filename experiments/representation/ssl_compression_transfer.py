"""Transfer locked AC15 mixed-precision policies to frozen C_ssl."""

import argparse
import fcntl
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.representation import adaptive_tensor_compression as c
from experiments.foundation_models import ssl_morphology as ssl

r = c.r

AC15 = r.SOURCE
C2 = c.C2

C3 = Path(
    'results/adaptive_tensor_compression'
)

SSL = Path(
    'results/self_supervised_learning'
)

ROOT = Path("results/ssl_compression_transfer_v1")

SEEDS = (42, 43, 44, 45, 46)

VARIANTS = (
    "raw",
    "uniform_8",
    "joint_8",
    "uniform_10",
    "joint_10",
)

# Limit CPU contention with extraction and MPS training.
r.ac.DEVICE = torch.device("cpu")
r.x3.DEVICE = r.ac.DEVICE
torch.set_num_threads(1)


def load_model(seed):
    saved = torch.load(
        SSL / f"C_ssl_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert saved["seed"] == seed
    assert saved["strategy"] == "C_ssl"

    model = r.ac.HierarchicalTransformer("H_physiological")

    model.load_state_dict(
        saved["state_dict"],
        strict=True,
    )

    return model.eval()


def save(path, **data):
    tmp = path.with_suffix(".partial")

    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)

    tmp.replace(path)


def policies():
    frame = pd.read_csv(C3 / "locked_allocations.csv")

    np.testing.assert_array_equal(
        frame["field"], np.arange(31)
    )

    result = {"raw": None}

    for name in VARIANTS[1:]:
        b = int(name.split("_")[-1])
        widths = frame[name].to_numpy()

        assert np.isin(widths, np.arange(4, 17)).all()
        assert widths.sum() == 31 * b

        if name.startswith("uniform"):
            assert (widths == b).all()

        result[name] = widths.astype(int)

    return result


def make_features(name, widths, ids, offsets,
                  center, scale, archives, stored):

    # Reuse completed C2 feature caches when available.
    precision = (
        32 if name == "raw"
        else int(name.split("_")[-1])
    )

    cached = C2 / f"features_{precision}bit.npy"

    if name == "raw" or name.startswith("uniform"):
        if cached.exists():
            try:
                x = np.load(cached, mmap_mode='r', allow_pickle=False)
                expected = (int(offsets[-1]), 12, 40)
                if x.shape != expected or x.dtype != np.float32:
                    raise ValueError('Unexpected C2 cache shape or dtype')
            except (ValueError, OSError, EOFError) as exc:
                print(f'REBUILD | {cached.name}: {exc}', flush=True)
            else:
                print('REUSED |', cached)
                return x

    x = np.empty(
        (offsets[-1], 12, 40),
        dtype=np.float32,
    )

    for j, ecg in enumerate(ids):
        values = r.raw_parameters(
            *r.read_tensor(archives[int(ecg)])
        )

        if widths is not None:
            packet = c.encode(values, widths)

            assert len(packet) == int(
                stored[name].loc[int(ecg), "packed_bytes"]
            )

            values = c.decode(packet)

        block = c.features(values, center, scale)

        lo, hi = offsets[j:j+2]

        assert block.shape == (hi-lo, 12, 40)

        x[lo:hi] = block

    return x


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("diagnostic", "attribution"),
        default="diagnostic",
    )

    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    digest = hashlib.sha256(Path(__file__).read_bytes())

    for file in [
        C3 / "locked_allocations.csv",
        C3 / "waveforms.csv",
        C2 / "cohort.npz",
        SSL / "C_ssl_ensemble.npz",
        Path(c.__file__),
        Path(r.__file__),
        Path(r.ac.__file__),
        Path(r.x3.__file__),
    ]:
        digest.update(file.read_bytes())

    digest.update(
        str(
            (AC15 / "beat_features.npz").stat().st_mtime_ns
        ).encode()
    )

    for seed in SEEDS:
        digest.update(
            (SSL / f"C_ssl_seed{seed}.pt").read_bytes()
        )

    from experiments.output_directory import output_directory
    out = output_directory('ssl_compression_transfer', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True)

    print("=== SSL COMPRESSION TRANSFER ===")
    print("Stage:", args.stage)
    print("Device: CPU")
    print("Output:", out)

    with np.load(
        SSL / "C_ssl_ensemble.npz",
        allow_pickle=False,
    ) as z:
        ids = z["ecg_id"]
        patients = z["patient_id"]
        y = z["actual"]
        e = z["eligible"].astype(bool)
        reference = z["seed_probabilities"]

        np.testing.assert_array_equal(
            z["classes"], ssl.CLASSES
        )
        np.testing.assert_array_equal(
            z["seeds"], SEEDS
        )

    assert len(ids) == len(np.unique(ids)) == 2146
    assert len(np.unique(patients)) == 1917
    assert reference.shape == (5, 2146, 5)

    with np.load(
        C2 / "cohort.npz",
        allow_pickle=False,
    ) as z:
        np.testing.assert_array_equal(z["ecg_id"], ids)
        np.testing.assert_array_equal(z["patient_id"], patients)

        sample = z["sample_idx"]
        donor_ids = z["donor_ecg_id"]
        assignment = z["donor_assignment"]

    assert len(np.unique(patients[sample])) == len(sample) == 128
    assert len(donor_ids) == 64
    assert not np.intersect1d(donor_ids, ids).size
    assert assignment.shape == sample.shape
    assert np.isin(assignment, np.arange(64)).all()

    variants = policies()

    stored = {}

    waveform = pd.read_csv(C3 / "waveforms.csv")

    for name in VARIANTS[1:]:
        g = waveform[
            waveform.variant == name
        ].set_index("ecg_id")

        assert g.index.is_unique
        assert set(g.index) == set(ids)

        stored[name] = g

    for b in (8, 10):
        np.testing.assert_array_equal(
            stored[f"uniform_{b}"].loc[ids, "packed_bytes"],
            stored[f"joint_{b}"].loc[ids, "packed_bytes"],
        )

    if args.stage == "diagnostic":
        c.verify_codec()

        with np.load(
            AC15 / "beat_features.npz",
            allow_pickle=False,
        ) as z:
            center = z["center"]
            scale = z["scale"]
            cache_ids = z["ecg_id"]
            cache_offsets = z["offsets"]

        lookup = {
            int(k): i
            for i, k in enumerate(cache_ids)
        }

        pos = np.array([
            lookup[int(k)] for k in ids
        ])

        offsets = np.r_[
            0,
            np.cumsum(
                cache_offsets[pos+1] - cache_offsets[pos]
            ),
        ]

        archives = r.inv.archive_index()

        donor_x, donor_offsets = c.assemble([
            c.features(v, center, scale)
            for v in c.load_values(donor_ids, archives)
        ])

        for name, widths in variants.items():
            path = out / f"{name}.npz"

            if path.exists():
                print("REUSED |", path)
                continue

            started = time.perf_counter()

            x = make_features(
                name, widths, ids, offsets,
                center, scale, archives, stored,
            )

            ps, hs, ds = [], [], []

            for j, seed in enumerate(SEEDS):
                model = load_model(seed)

                with torch.inference_mode():
                    hidden, p, _ = r.x3.extract(
                        model,
                        x,
                        offsets,
                        np.arange(len(ids)),
                    )

                    if name == "raw":
                        error = np.max(
                            np.abs(p - reference[j])
                        )

                        assert error <= 2e-4, (
                            f"Frozen SSL reproduction mismatch: {error}"
                        )

                        print(
                            f"PASS | Frozen seed {seed} "
                            f"max error={error:.8g}"
                        )

                        donor_hidden, _, _ = r.x3.extract(
                            model,
                            donor_x,
                            donor_offsets,
                            np.arange(len(donor_ids)),
                        )

                        ds.append(donor_hidden[assignment])

                    assert np.isfinite(p).all()
                    assert np.isfinite(hidden).all()

                    ps.append(p)
                    hs.append(hidden[sample])

                print("EVALUATED |", name, seed, flush=True)

            seed_p = np.stack(ps)

            save(
                path,
                ecg_id=ids,
                patient_id=patients,
                actual=y,
                eligible=e,
                classes=np.array(ssl.CLASSES),
                seeds=np.array(SEEDS),
                probabilities=seed_p.mean(
                    axis=0, dtype=np.float64
                ),
                seed_probabilities=seed_p,
                hidden=np.stack(hs),
                explanation_indices=sample,
                donor_hidden=np.array(ds),
            )

            del x

            print(
                f"SAVED | {name} | "
                f"{(time.perf_counter()-started)/60:.2f} min"
            )

        with np.load(
            out / "raw.npz", allow_pickle=False
        ) as z:
            p0 = z["probabilities"]

        rows = []

        for name in VARIANTS:
            with np.load(
                out / f"{name}.npz",
                allow_pickle=False,
            ) as z:
                np.testing.assert_array_equal(z["ecg_id"], ids)
                p = z["probabilities"]

            metrics = ssl.metrics(y, e, p).set_index("class")

            row = {
                "variant": name,
                "AUROC": metrics.loc["MACRO", "AUROC"],
                "AP": metrics.loc["MACRO", "AP"],
                "F1": metrics.loc["MACRO", "F1"],
                "HYP_AP": metrics.loc["HYP", "AP"],
                "probability_MAE": np.abs(p-p0)[e].mean(),
                "decision_flips": int(
                    (((p>=0.5)!=(p0>=0.5)) & e).sum()
                ),
                "compression": 1.0,
                "C3_median_rmse_uV": 0.0,
            }

            if name != "raw":
                g = stored[name]

                row["compression"] = (
                    g.original_bytes.sum() / g.packed_bytes.sum()
                )
                row["C3_median_rmse_uV"] = g.rmse_uV.median()

            rows.append(row)

        summary = pd.DataFrame(rows)

        summary.to_csv(
            out / "diagnostic_summary.csv",
            index=False,
        )

        print(summary.round(6).to_string(index=False))
        print("PASS | Locked AC15 policies evaluated on frozen SSL")

    else:
        # Evaluate exact 4,096-coalition Shapley values.
        with np.load(
            out / "raw.npz", allow_pickle=False
        ) as z:
            donors = z["donor_hidden"]

        assert donors.shape == (5, 128, 12, r.ac.WIDTH)

        masks, weights = r.shapley_weights()

        for name in VARIANTS:
            target = out / f"shapley_{name}.npz"

            if target.exists():
                print("REUSED |", target)
                continue

            with np.load(
                out / f"{name}.npz",
                allow_pickle=False,
            ) as z:
                np.testing.assert_array_equal(
                    z["explanation_indices"], sample
                )

                hidden = z["hidden"]

            phi = []

            for j, seed in enumerate(SEEDS):
                model = load_model(seed)

                with torch.inference_mode():
                    phi.append(
                        r.shapley(
                            model,
                            hidden[j],
                            donors[j],
                            masks,
                            weights,
                        )
                    )

                print("SHAPLEY |", name, seed, flush=True)

            seed_phi = np.stack(phi)

            save(
                target,
                ecg_id=ids[sample],
                patient_id=patients[sample],
                classes=np.array(ssl.CLASSES),
                seeds=np.array(SEEDS),
                shapley=seed_phi.mean(axis=0),
                seed_shapley=seed_phi,
            )

        with np.load(
            out / "shapley_raw.npz",
            allow_pickle=False,
        ) as z:
            phi0 = z["shapley"]

        rows = []

        for name in VARIANTS[1:]:
            with np.load(
                out / f"shapley_{name}.npz",
                allow_pickle=False,
            ) as z:
                phi = z["shapley"]

            for k, task in enumerate(ssl.CLASSES):
                keep = e[sample, k]

                a = phi0[keep, k]
                b = phi[keep, k]

                cosine = (a*b).sum(axis=-1) / np.maximum(
                    np.linalg.norm(a, axis=-1)
                    * np.linalg.norm(b, axis=-1),
                    1e-12,
                )

                rows.append({
                    "variant": name,
                    "class": task,
                    "ECGs": int(keep.sum()),
                    "cosine": cosine.mean(),
                    "relative_L1": (
                        np.abs(a-b).sum()
                        / max(np.abs(a).sum(), 1e-12)
                    ),
                    "top_lead_agreement": np.mean(
                        np.abs(a).argmax(axis=-1)
                        == np.abs(b).argmax(axis=-1)
                    ),
                })

        frame = pd.DataFrame(rows)

        frame.to_csv(
            out / "attribution_summary.csv",
            index=False,
        )

        print(
            frame.groupby("variant")[
                ["cosine", "relative_L1", "top_lead_agreement"]
            ].mean().round(6).to_string()
        )

    print("DONE |", out)


if __name__ == "__main__":
    main()
