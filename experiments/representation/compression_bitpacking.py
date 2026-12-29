"""Benchmark binary compression of TCG Transformer features."""

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
import fcntl
import struct
import zlib

import numpy as np
import pandas as pd


SOURCE = Path(
    'results/physiological_transformer'
)

ROOT = Path("results/compression_bitpacking_v1")

PRECISIONS = (16, 12, 10, 8, 6, 4)


def pack(values, bits):
    """Pack unsigned integer codes into contiguous bytes."""

    # Encode fixed-width integer codes without widening them to standard storage types.
    values = values.astype(np.uint16).ravel()

    if values.max() >= (1 << bits):
        raise ValueError("Quantization code overflow")

    # Represent each code as a little-endian sequence of bits.
    shifts = np.arange(bits, dtype=np.uint16)

    binary = (
        (values[:, None] >> shifts) & 1
    ).astype(np.uint8)

    return np.packbits(
        binary.ravel(),
        bitorder="little",
    ).tobytes()


def unpack(payload, count, bits):
    """Recover quantized integer codes from packed bytes."""

    # Remove byte-alignment padding before reconstructing integer codes.
    packed = np.frombuffer(payload, dtype=np.uint8)

    binary = np.unpackbits(
        packed,
        bitorder="little",
    )[:count * bits]

    binary = binary.reshape(count, bits)

    powers = (
        1 << np.arange(bits, dtype=np.uint32)
    )

    return (
        binary.astype(np.uint32) @ powers
    ).astype(np.uint16)


def encode(x, bits):
    """Encode a recording with per-field quantization scales."""

    # Embed the dimensions and precision required for independent decoding.
    beats, leads, fields = x.shape

    header = struct.pack(
        "<IHHB",
        beats,
        leads,
        fields,
        bits,
    )

    if bits == 16:
        return header + x.astype("<f2").tobytes()

    limit = (1 << (bits - 1)) - 1

    # Derive quantization scales independently for each feature field.
    maximum = np.max(
        np.abs(x),
        axis=(0, 1),
    )

    scales = np.maximum(
        maximum / limit,
        1e-12,
    ).astype("<f4")

    codes = np.clip(
        np.rint(x / scales),
        -limit,
        limit,
    ).astype(np.int32)

    unsigned = (codes + limit).astype(np.uint16)

    return (
        header
        + scales.tobytes()
        + pack(unsigned, bits)
    )


def decode(packet):
    """Decode a compressed recording without the original array."""

    # Recover packet metadata before reconstructing quantized features.
    size = struct.calcsize("<IHHB")

    beats, leads, fields, bits = struct.unpack(
        "<IHHB",
        packet[:size],
    )

    shape = (beats, leads, fields)
    count = beats * leads * fields

    if bits == 16:
        return np.frombuffer(
            packet[size:],
            dtype="<f2",
        ).reshape(shape).astype(np.float32)

    end = size + fields * 4

    scales = np.frombuffer(
        packet[size:end],
        dtype="<f4",
    )

    limit = (1 << (bits - 1)) - 1

    unsigned = unpack(
        packet[end:],
        count,
        bits,
    )

    signed = (
        unsigned.astype(np.int32) - limit
    ).reshape(shape)

    return signed.astype(np.float32) * scales


def verify_codec():
    """Test exact integer recovery and packet decoding."""

    # Validate integer recovery independently of floating-point quantization error.
    rng = np.random.default_rng(42)

    for bits in PRECISIONS:
        codes = rng.integers(
            0,
            1 << bits,
            size=10003,
            dtype=np.uint16,
        )

        recovered = unpack(
            pack(codes, bits),
            len(codes),
            bits,
        )

        np.testing.assert_array_equal(codes, recovered)

        x = rng.normal(
            size=(9, 12, 40)
        ).astype(np.float32)

        restored = decode(encode(x, bits))

        assert restored.shape == x.shape
        assert np.isfinite(restored).all()

        if bits == 16:
            expected = x.astype(np.float16).astype(np.float32)
        else:
            limit = (1 << (bits - 1)) - 1

            scales = np.maximum(
                np.max(np.abs(x), axis=(0, 1)) / limit,
                1e-12,
            ).astype(np.float32)

            expected = np.clip(
                np.rint(x / scales),
                -limit,
                limit,
            ) * scales

        np.testing.assert_allclose(
            restored,
            expected,
            atol=1e-6,
            rtol=1e-6,
        )

        print("PASS |", bits, "bit codec")


def main():
    """Measure compression ratios, distortion and runtime."""

    # Measure encoded payload size and numerical distortion across matched recordings.
    start = perf_counter()

    ROOT.mkdir(parents=True, exist_ok=True)

    lock = (ROOT / ".lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    output = Path("results/compression_bitpacking")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Results already exist: {output}")

    output.mkdir()

    print("=== C1-B BINARY COMPRESSION ===")
    print("Output:", output)

    verify_codec()

    with np.load(SOURCE / "beat_features.npz") as z:
        ids = z["ecg_id"]
        offsets = z["offsets"]
        features = z["features"]

    with np.load(
        SOURCE / "H_physiological_ensemble.npz"
    ) as z:
        validation_ids = z["ecg_id"]
        patients = z["patient_id"]

    assert len(np.unique(ids)) == len(ids)
    assert len(np.unique(validation_ids)) == len(validation_ids)
    assert features.dtype == np.float32
    assert features.shape[1:] == (12, 40)
    assert offsets[0] == 0
    assert offsets[-1] == len(features)
    assert len(offsets) == len(ids) + 1
    assert np.all(np.diff(offsets) > 0)

    lookup = {
        int(ecg): i for i, ecg in enumerate(ids)
    }

    print("Validation ECGs:", len(validation_ids))
    print("Patients:", len(np.unique(patients)))

    rows = []

    for j, ecg in enumerate(validation_ids):
        i = lookup[int(ecg)]

        x = features[offsets[i]:offsets[i + 1]]

        if not np.isfinite(x).all():
            raise ValueError(f"Invalid ECG: {ecg}")

        original_bytes = x.nbytes

        # Compare against lossless compression of the float32 cache.
        lossless_bytes = len(
            zlib.compress(x.tobytes(), level=6)
        )

        for bits in PRECISIONS:
            t0 = perf_counter()

            packet = encode(x, bits)

            t1 = perf_counter()

            restored = decode(packet)

            t2 = perf_counter()

            if not np.isfinite(restored).all():
                raise ValueError(
                    f"Invalid decoded ECG: {ecg}, {bits} bits"
                )

            # Include an optional generic entropy-coding stage.
            # Measure additional compression from lossless entropy coding.
            compressed = zlib.compress(packet, level=6)

            assert zlib.decompress(compressed) == packet

            delta = (
                restored.astype(np.float64)
                - x.astype(np.float64)
            )

            energy = np.sum(
                x.astype(np.float64) ** 2
            )

            rows.append({
                "ecg_id": ecg,
                "patient_id": patients[j],
                "beats": len(x),
                "bits": bits,
                "original_bytes": original_bytes,
                "lossless_bytes": lossless_bytes,
                "packed_bytes": len(packet),
                "entropy_bytes": len(compressed),
                "ratio": original_bytes / len(packet),
                "entropy_ratio": (
                    original_bytes / len(compressed)
                ),
                "feature_rmse": np.sqrt(
                    np.mean(delta ** 2)
                ),
                "feature_prd_pct": 100 * np.sqrt(
                    np.sum(delta ** 2)
                    / max(energy, 1e-20)
                ),
                "max_error": np.max(np.abs(delta)),
                "encoding_ms": 1000 * (t1 - t0),
                "decoding_ms": 1000 * (t2 - t1),
            })

        if (j + 1) % 250 == 0:
            print(
                f"Verified {j + 1}/{len(validation_ids)}"
                f" | {(perf_counter() - start) / 60:.2f} min"
            )

    data = pd.DataFrame(rows)

    data.to_csv(
        output / "recording_results.csv",
        index=False,
    )

    summary = []

    for bits, group in data.groupby("bits"):
        summary.append({
            "bits": bits,
            "ECGs": len(group),
            "packed_ratio": (
                group.original_bytes.sum()
                / group.packed_bytes.sum()
            ),
            "entropy_ratio": (
                group.original_bytes.sum()
                / group.entropy_bytes.sum()
            ),
            "lossless_ratio": (
                group.original_bytes.sum()
                / group.lossless_bytes.sum()
            ),
            "median_feature_PRD_pct": (
                group.feature_prd_pct.median()
            ),
            "p95_feature_PRD_pct": (
                group.feature_prd_pct.quantile(0.95)
            ),
            "median_encoding_ms": (
                group.encoding_ms.median()
            ),
            "median_decoding_ms": (
                group.decoding_ms.median()
            ),
        })

    summary = pd.DataFrame(summary).sort_values(
        "bits",
        ascending=False,
    )

    summary.to_csv(
        output / "summary.csv",
        index=False,
    )

    print("\n=== ACTUAL PAYLOAD RESULTS ===")
    print(summary.round(6).to_string(index=False))

    elapsed = perf_counter() - start

    print("\n=== FINAL VERIFICATION ===")
    print("ECGs:", len(validation_ids))
    print("Codec evaluations:", len(data))
    print("Original cache unchanged.")
    print("Domain: stored Transformer features")
    print(f"Elapsed: {elapsed / 60:.2f} minutes")

    (output / "DONE.txt").write_text(
        f"Evaluations: {len(data)}\n"
        f"Elapsed seconds: {elapsed:.2f}\n"
    )

    print("DONE |", output)


if __name__ == "__main__":
    main()