"""Synthetic tests; no research data or checkpoints are accessed."""

import json
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

from reproducibility.provenance import run, sha256


class ProvenanceTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        subprocess.run(
            ["git", "init", "-q", str(self.root)],
            check=True
        )

        self.source = self.root / "synthetic.py"
        self.source.write_text("print('synthetic')\n")

        self.input = self.root / "input.txt"
        self.input.write_text("original input")

        subprocess.run(
            ["git", "add", "synthetic.py"],
            cwd=self.root, check=True
        )

        subprocess.run(
            [
                "git",
                "-c", "user.name=Provenance Test",
                "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false",
                "commit", "-qm", "synthetic fixture"
            ],
            cwd=self.root, check=True
        )

    def tearDown(self):
        self.temp.cleanup()

    def execute(self, code):
        return run(
            root=self.root,
            command=[sys.executable, "-c", code],
            inputs=["input.txt"],
            outputs=["output.txt"],
            manifest_dir=self.root / "manifests",
            seeds=[42]
        )

    def test_success(self):
        record = self.execute(
            "from pathlib import Path; "
            "Path('output.txt').write_text('result')"
        )

        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["exit_code"], 0)
        self.assertFalse(record["source_changes"])
        self.assertFalse(record["input_changes"])

        self.assertEqual(
            record["outputs_after"]["output.txt"]["sha256"],
            sha256(self.root / "output.txt")
        )

        manifest = (
            self.root / "manifests"
            / f"{record['run_id']}.json"
        )

        self.assertEqual(
            json.loads(manifest.read_text()), record
        )

    def test_failed_execution(self):
        record = self.execute(
            "import sys; sys.exit(7)"
        )

        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["exit_code"], 7)

    def test_source_mutation(self):
        record = self.execute(
            "from pathlib import Path; "
            "Path('synthetic.py').write_text('changed'); "
            "Path('output.txt').write_text('result')"
        )

        self.assertEqual(
            record["status"], "integrity_warning"
        )

        self.assertIn(
            "synthetic.py", record["source_changes"]
        )

    def test_input_mutation(self):
        record = self.execute(
            "from pathlib import Path; "
            "Path('input.txt').write_text('changed'); "
            "Path('output.txt').write_text('result')"
        )

        self.assertEqual(
            record["status"], "integrity_warning"
        )

        self.assertIn(
            "input.txt", record["input_changes"]
        )

    def test_missing_output(self):
        record = self.execute("pass")

        self.assertEqual(
            record["status"], "output_warning"
        )

    def test_missing_input(self):
        with self.assertRaises(FileNotFoundError):
            run(
                root=self.root,
                command=[sys.executable, "-c", "pass"],
                inputs=["missing.txt"],
                outputs=["output.txt"],
                manifest_dir=self.root / "manifests"
            )

    def test_unchanged_output(self):
        (self.root / "output.txt").write_text("existing")

        record = self.execute("pass")

        self.assertEqual(
            record["status"], "output_warning"
        )


if __name__ == "__main__":
    unittest.main()
