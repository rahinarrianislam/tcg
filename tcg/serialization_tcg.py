"""Lossless SafeTensors serialization for the physiological Transformer."""

from collections import OrderedDict
from pathlib import Path
import hashlib
import json
import struct

import torch
from safetensors.torch import load_file, save_file


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def encode(obj, tensors):
    if isinstance(obj, torch.Tensor):
        key = f"tensor_{len(tensors):06d}"
        tensors[key] = obj.detach().cpu().contiguous().clone()
        return {"type": "tensor", "key": key}

    if type(obj) in (dict, OrderedDict):
        node = {
            "type": type(obj).__name__,
            "items": [
                [encode(k, tensors), encode(v, tensors)]
                for k, v in obj.items()
            ],
        }
        if hasattr(obj, "_metadata"):
            node["metadata"] = encode(obj._metadata, tensors)
        return node

    if type(obj) in (list, tuple):
        return {
            "type": type(obj).__name__,
            "items": [encode(v, tensors) for v in obj],
        }

    if type(obj) is float:
        return {
            "type": "float",
            "hex": struct.pack(">d", obj).hex(),
        }

    if type(obj) in (str, int, bool, type(None)):
        return {"type": type(obj).__name__, "value": obj}

    raise TypeError(f"Unsupported checkpoint type: {type(obj)}")


def decode(node, tensors):
    kind = node["type"]

    if kind == "tensor":
        return tensors[node["key"]]

    if kind in ("dict", "OrderedDict"):
        cls = OrderedDict if kind == "OrderedDict" else dict
        result = cls(
            (decode(k, tensors), decode(v, tensors))
            for k, v in node["items"]
        )
        if "metadata" in node:
            result._metadata = decode(node["metadata"], tensors)
        return result

    if kind in ("list", "tuple"):
        items = [decode(v, tensors) for v in node["items"]]
        return tuple(items) if kind == "tuple" else items

    if kind == "float":
        return struct.unpack(
            ">d", bytes.fromhex(node["hex"])
        )[0]

    if kind in ("str", "int", "bool", "NoneType"):
        return node["value"]

    raise ValueError(f"Unknown checkpoint node: {kind}")


def export_checkpoint(bundle, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    tensors = {}
    structure = encode(bundle, tensors)

    save_file(
        tensors,
        str(directory / "model.safetensors"),
        metadata={
            "format": "tcg-physiological-transformer",
            "serialization_version": "1",
        },
    )

    (directory / "checkpoint_structure.json").write_text(
        json.dumps(structure, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return len(tensors)


def load_checkpoint(directory):
    directory = Path(directory)

    structure = json.loads(
        (directory / "checkpoint_structure.json").read_text(
            encoding="utf-8"
        )
    )

    tensors = load_file(
        str(directory / "model.safetensors"),
        device="cpu",
    )

    return decode(structure, tensors)


def verify_exact(original, restored, path="bundle"):
    require(
        type(original) is type(restored),
        f"{path}: type mismatch",
    )

    if isinstance(original, torch.Tensor):
        require(
            original.dtype == restored.dtype,
            f"{path}: dtype mismatch",
        )
        require(
            original.shape == restored.shape,
            f"{path}: shape mismatch",
        )

        a = original.detach().cpu().contiguous().reshape(-1)
        b = restored.detach().cpu().contiguous().reshape(-1)

        require(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
            f"{path}: tensor bytes differ",
        )
        return 1

    if isinstance(original, dict):
        require(
            list(original.keys()) == list(restored.keys()),
            f"{path}: key or ordering mismatch",
        )

        count = 0

        for key in original:
            count += verify_exact(
                original[key],
                restored[key],
                f"{path}.{key}",
            )

        require(
            hasattr(original, "_metadata")
            == hasattr(restored, "_metadata"),
            f"{path}: metadata presence mismatch",
        )

        if hasattr(original, "_metadata"):
            count += verify_exact(
                original._metadata,
                restored._metadata,
                f"{path}._metadata",
            )

        return count

    if isinstance(original, (list, tuple)):
        require(
            len(original) == len(restored),
            f"{path}: length mismatch",
        )

        return sum(
            verify_exact(a, b, f"{path}[{i}]")
            for i, (a, b) in enumerate(zip(original, restored))
        )

    if type(original) is float:
        require(
            struct.pack(">d", original)
            == struct.pack(">d", restored),
            f"{path}: float bytes differ",
        )
    else:
        require(
            original == restored,
            f"{path}: value mismatch",
        )

    return 0
