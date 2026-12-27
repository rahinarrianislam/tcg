"""Complete the existing Sadia wearable reconstruction benchmark."""

import fcntl
from pathlib import Path

from experiments.wearable import reconstruction_benchmark as b
from experiments.wearable import reconstruction_results as r


def main():
    # Acquire an exclusive lock before completing the wearable benchmark.
    print("=== SADIA WEARABLE BENCHMARK ===")

    b.RUN.mkdir(parents=True, exist_ok=True)

    lock = (b.RUN / ".completion.lock").open("a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB,
    )

    expected = []

    conditions = [(42, "clean")] + [
        (seed, f"{snr}dB")
        for snr in b.CONDITIONS
        for seed in b.SEEDS
    ]

    for recording in b.RECORDINGS:
        for seed, condition in conditions:
            for first in range(
                0, r.WINDOW_COUNTS[recording], 25
            ):
                expected.append(
                    b.RUN / (
                        f"{recording}_{condition}_"
                        f"seed{seed}_{first:05d}.csv"
                    )
                )

    missing = [p for p in expected if not p.is_file()]

    print("Expected checkpoints:", len(expected))
    print("Completed checkpoints:", len(expected)-len(missing))
    print("Missing checkpoints:", len(missing))

    # Resume existing work without changing completed checkpoints.
    if missing:
        b.main()

    r.main()

    (b.RUN / "ANALYSIS_DONE.txt").write_text(
        "Sadia reconstruction benchmark and analysis completed.\n"
    )

    print("DONE | SADIA", b.RUN)


if __name__ == "__main__":
    main()
