"""Audit experiment inventories and historical research records."""

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import ast
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reproducibility"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def relative(path):
    return path.relative_to(ROOT).as_posix()

def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")

def main():
    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = REP / "audits" / stamp
    output.mkdir(parents=True, exist_ok=False)

    manifest = json.loads(
        (REP / "experiment_manifest.json").read_text()
    )

    historical = {
        item["path"]: item["sha256"]
        for item in manifest["experiment_modules"]
    }

    modules = []
    candidates = []
    seen = set()

    pattern = re.compile(
        r"fold|partition|train_test_split|"
        r"groupkfold|holdout|held.out|"
        r"validation_split|test_split",
        re.IGNORECASE
    )

    for path in sorted((ROOT / "experiments").rglob("*.py")):
        if path.name == "__init__.py":
            continue

        name = relative(path)
        seen.add(name)
        sha = digest(path)
        source = path.read_text(encoding="utf-8")

        try:
            ast.parse(source)
            syntax = "pass"
        except SyntaxError:
            syntax = "fail"

        if name not in historical:
            status = "new_since_manifest"
        elif historical[name] == sha:
            status = "historical_hash_match"
        else:
            status = "changed_since_manifest"

        modules.append({
            "path": name,
            "sha256": sha,
            "syntax": syntax,
            "inventory_status": status,
            "scientific_validation": "not_assessed"
        })

        references = [
            {"line": number, "source": line.strip()}
            for number, line in enumerate(
                source.splitlines(), 1
            )
            if pattern.search(line)
        ]

        if references:
            candidates.append({
                "path": name,
                "references": references,
                "access_classification": "unresolved"
            })

    missing = sorted(set(historical) - seen)

    provenance = []
    for path in sorted(
        (ROOT / "results/_provenance").rglob("*.json")
    ):
        try:
            record = json.loads(path.read_text())
            provenance.append({
                "path": relative(path),
                "run_id": record.get("run_id"),
                "status": record.get("status"),
                "sha256": digest(path)
            })
        except (OSError, ValueError):
            provenance.append({
                "path": relative(path),
                "status": "unreadable"
            })

    summary = {
        "generated_at_utc": stamp,
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, text=True
        ).strip(),
        "historical_modules": len(historical),
        "current_modules": len(modules),
        "inventory_status": dict(Counter(
            m["inventory_status"] for m in modules
        )),
        "syntax_status": dict(Counter(
            m["syntax"] for m in modules
        )),
        "missing_historical_modules": missing,
        "partition_reference_modules": len(candidates),
        "historical_completion_records": len(
            manifest.get("completed_runs", [])
        ),
        "provenance_status": dict(Counter(
            p["status"] for p in provenance
        )),
        "scientific_validation": "not_assessed"
    }

    save_json(output / "summary.json", summary)
    save_json(output / "experiment_inventory.json", modules)
    save_json(output / "benchmark_candidates.json", candidates)
    save_json(output / "provenance_inventory.json", provenance)

    print(json.dumps(summary, indent=2))
    print(f"\nAudit directory: {output}")

if __name__ == "__main__":
    main()
