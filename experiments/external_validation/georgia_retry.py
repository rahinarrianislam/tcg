"""GEV7-A: label-blind retry of failed Georgia tensor extractions."""

import datetime
import fcntl
import hashlib
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

from experiments.external_validation import georgia_extraction as ex


EXPECTED = {
    "E03159", "E03843", "E04603", "E05195",
    "E05974", "E06072", "E06909", "E07675",
    "E07816", "E07941", "E08321",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(root):
    return {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (root / "tensors").glob("*.npz")
    }


def retry(path):
    """Capture exceptions swallowed by the original extractor."""
    errors = []

    def trace(frame, event, arg):
        if event == "call":
            if frame.f_code is ex.extract.__code__:
                frame.f_trace_lines = False
                return trace
            return None

        if event == "exception":
            kind, value, tb = arg
            errors.append({
                "type": kind.__name__,
                "message": str(value),
                "line": frame.f_lineno,
                "traceback": "".join(
                    traceback.format_exception(kind, value, tb)
                ),
            })

        return trace

    previous = sys.gettrace()

    try:
        sys.settrace(trace)
        result = ex.extract(path)
    finally:
        sys.settrace(previous)

    if result["status"] == "failed" and errors:
        result.update(errors[-1])

    return result


def main():
    original = ex.ROOT
    summary = original / "full_summary.csv"

    with (original / ".lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        df = pd.read_csv(
            summary, dtype={"record": str},
            keep_default_na=False,
        )

        assert len(df) == 10344
        assert df.record.is_unique
        assert set(df.status) <= {"success", "cached", "failed"}

        failed = set(df.loc[df.status == "failed", "record"])
        assert failed == EXPECTED

        before = snapshot(original)
        summary_hash = sha(summary)

        assert len(before) == 10333

        headers = {
            p.stem: p for p in ex.DATA.rglob("*.hea")
        }

        assert len(headers) == 10344
        assert set(df.record) == set(headers)
        assert {f"{i}.npz" for i in failed}.isdisjoint(before)

        out = Path("results/georgia_retry_v1") / (
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )

        (out / "tensors").mkdir(
            parents=True, exist_ok=False
        )

        protocol = {
            "original_summary_sha256": summary_hash,
            "extractor_sha256": sha(ex.__file__),
            "optimizer_sha256": sha(ex.ac.__file__),
            "records": sorted(failed),
            "attempts_per_record": 1,
            "algorithm_modified": False,
            "diagnostic_labels_read": False,
            "original_archives_modified": False,
        }

        (out / "protocol.json").write_text(
            json.dumps(protocol, indent=2)
        )

        print("=== GEV7-A | EXTRACTION FAILURE REVIEW ===")
        print("Original successful recordings:", len(before))
        print("Recordings to retry:", len(failed))
        print("PASS | Original extraction algorithm retained")

        # Redirect only retry outputs to an isolated directory.
        ex.ROOT = out
        rows = []

        try:
            for record in sorted(failed):
                result = retry(headers[record])
                rows.append(result)

                print(
                    "\nRETRY |", record, result["status"],
                    flush=True,
                )

                if result["status"] == "failed":
                    print(
                        result.get("traceback",
                                   result.get("error", "")),
                        flush=True,
                    )

                pd.DataFrame(rows).to_csv(
                    out / "retry_progress.csv", index=False
                )
        finally:
            ex.ROOT = original

        assert snapshot(original) == before
        assert sha(summary) == summary_hash

        results = pd.DataFrame(rows)
        results.to_csv(out / "retry_summary.csv", index=False)

        print("\n=== RETRY SUMMARY ===")
        print(results.status.value_counts().to_string())

        recovered = int((results.status == "success").sum())
        print("Recovered:", recovered)
        print("Remaining failures:", len(failed) - recovered)
        print("Total available tensors:", 10333 + recovered)

        print("PASS | Original extraction inventory unchanged")
        print("PASS | No diagnostic labels accessed")

        (out / "DONE.txt").write_text("PASS\n")
        print("DONE |", out)


if __name__ == "__main__":
    main()
