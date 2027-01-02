"""Public inference interface for the TCG Physiological Transformer."""

from pathlib import Path
import hashlib
import json

import numpy as np

from .modeling_tcg import PhysiologicalEnsemble, read_record
from .serialization_tcg import load_checkpoint


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class TCGModel:
    """Frozen physiological Transformer ensemble for fitted TCG recordings."""

    def __init__(self, ensemble, config):
        self._ensemble = ensemble
        self.config = config
        self.codes = tuple(ensemble.codes)

    @classmethod
    def from_pretrained(cls, directory):
        """Restore a verified local release without pickle."""
        directory = Path(directory).expanduser().resolve()

        config = json.loads(
            (directory / "config.json").read_text()
        )

        for name, expected in config["artifact_sha256"].items():
            if digest(directory / name) != expected:
                raise ValueError(
                    f"Artifact integrity failure: {name}"
                )

        bundle = load_checkpoint(directory)
        ensemble = PhysiologicalEnsemble(bundle)

        if list(ensemble.codes) != config["codes"]:
            raise ValueError("Statement vocabulary mismatch")

        if bundle["seeds"] != config["ensemble_seeds"]:
            raise ValueError("Ensemble seed mismatch")

        return cls(ensemble, config)

    def predict_batch(self, paths, batch_size=24):
        """Return aligned predictions for fitted recording archives."""
        if isinstance(paths, (str, Path)):
            raise TypeError("Pass a sequence of recording paths")

        paths = list(paths)

        if not paths:
            raise ValueError("No recording paths supplied")

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        ids = []
        outputs = []

        for start in range(0, len(paths), batch_size):
            records = [
                read_record(Path(path))
                for path in paths[start:start + batch_size]
            ]

            ids.extend(record[0] for record in records)
            outputs.append(self._ensemble(records))

        probabilities = np.concatenate(
            [out["enhanced"] for out in outputs],
            axis=0,
        )

        members = np.concatenate(
            [out["members"] for out in outputs],
            axis=1,
        )

        result = {
            "ecg_id": np.asarray(ids, dtype=np.int64),
            "codes": self.codes,
            "probabilities": probabilities,
            "member_probabilities": members,
            "ensemble_disagreement": members.std(axis=0),
        }

        for name in ("native_logits", "corrections", "acute"):
            result[name] = np.concatenate(
                [out[name] for out in outputs],
                axis=1,
            )

        return result

    def predict(self, path):
        """Return predictions for one fitted recording."""
        batch = self.predict_batch([path])

        return {
            "ecg_id": int(batch["ecg_id"][0]),
            "codes": self.codes,
            "probabilities": dict(zip(
                self.codes,
                map(float, batch["probabilities"][0]),
            )),
            "member_probabilities": (
                batch["member_probabilities"][:, 0]
            ),
            "ensemble_disagreement": dict(zip(
                self.codes,
                map(float, batch["ensemble_disagreement"][0]),
            )),
            "native_logits": batch["native_logits"][:, 0],
            "corrections": batch["corrections"][:, 0],
            "acute": batch["acute"][:, 0],
        }
