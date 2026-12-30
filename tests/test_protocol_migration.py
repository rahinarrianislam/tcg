"""Exercise both manifest formats without changing historical records."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from reproducibility.verification.historical_artifacts import verify_artifacts


class TestProtocolMigration(unittest.TestCase):
    def test_old_and_current_manifest_keys(self):
        old = "docs/experiments/U4D.md"
        current = "experiments/representation/protocols/U4D.md"
        data = Path(current).read_bytes()
        entry = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            record = {
                "status": "completed",
                "exit_code": 0,
                "outputs_after": {current: entry},
            }
            for key in (old, current):
                record["inputs_before"] = {key: entry}
                path.write_text(json.dumps(record))
                verify_artifacts(path, Path(current).parent, current)
            record["inputs_before"] = {old: dict(entry, sha256="0" * 64)}
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(RuntimeError, "Artifact mismatch"):
                verify_artifacts(path, Path(current).parent, current)
