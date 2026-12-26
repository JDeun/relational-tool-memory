"""Verify Field child files against a sealed aggregate without importing model code."""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

MATRICES = ("earlier", "source", "delta", "post", "exit")
READS = ("level", "trend", "message", "amplitude", "joint", "score", "final")
LENGTHS = ("lengths", "briefLengths")
TIMING = ("ns", "baseline", "peak")
FIELDS = MATRICES + READS + ("relation", "tail", "pending", "bits")
KEYS = FIELDS + LENGTHS + TIMING


def _load(payload, name, keys):
    with np.load(BytesIO(payload), allow_pickle=False) as stream:
        if len(stream.files) != len(keys) or set(stream.files) != set(keys):
            raise ValueError(f"Unexpected fields in {name}")
        return dict(stream)


def _resources(data, name):
    if (
        (data["ns"] <= 0).any()
        or (data["baseline"] <= 0).any()
        or (data["peak"] < data["baseline"]).any()
    ):
        raise ValueError(f"Invalid resource measurement in {name}")


def _check_aggregate(data):
    if data["source"].ndim != 5 or not data["source"].shape[-1]:
        raise ValueError("Invalid hidden width")
    width = data["source"].shape[-1]
    schema = {
        **dict.fromkeys(MATRICES, (np.float32, (8, width))),
        **dict.fromkeys(READS, (np.float64, (8,))),
        "relation": (np.float64, (4,)),
        "tail": (np.float32, (8,)),
        "pending": (np.bool_, (8,)),
        "bits": (np.bool_, (8,)),
        **dict.fromkeys(LENGTHS, (np.int64, (8,))),
        **dict.fromkeys(TIMING, (np.int64, ())),
    }
    for key, (dtype, dims) in schema.items():
        a = data[key]
        if a.dtype != dtype or a.shape != (2, 8, 8) + dims or not np.isfinite(a).all():
            raise ValueError(f"Invalid aggregate field {key}")
    for key in LENGTHS:
        a = data[key]
        if (a <= 0).any() or not (a == a[0, 0]).all():
            raise ValueError(f"Inconsistent {key} across plans or arms")
    _resources(data, "pass.npz")
    rng = np.random.default_rng(986901)
    expected = np.stack([rng.permutation(16) for _ in range(8)])
    order = data["order"]
    if order.dtype != np.int64 or not np.array_equal(order, expected):
        raise ValueError("Invalid execution order")


def _child(path, data, index, *, warm=False):
    payload = path.read_bytes()
    child = _load(payload, path.name, KEYS)
    for name in KEYS:
        ref = data[name][index]
        value = child[name]
        if (
            value.shape != ref.shape
            or value.dtype != ref.dtype
            or (not (warm and name in TIMING) and value.tobytes() != ref.tobytes())
        ):
            raise ValueError(f"Stored batch mismatch in {path.name}/{name}")
    if warm:
        _resources(child, path.name)
    return hashlib.sha256(payload).hexdigest()


def compare(folder, digest):
    """Authenticate the aggregate before loading, then compare all 129 children."""
    folder = Path(folder)
    manifest = (folder / "pass.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != digest:
        raise ValueError("Field manifest does not match commitment")
    raw = json.loads(manifest)["raw"]
    payload = (folder / "pass.npz").read_bytes()
    if hashlib.sha256(payload).hexdigest() != raw:
        raise ValueError("Field aggregate does not match commitment")
    data = _load(payload, "pass.npz", KEYS + ("order",))
    del payload
    _check_aggregate(data)
    hashes = {"warm.npz": _child(folder / "warm.npz", data, (0, 0, 0), warm=True)}
    for batch, slots in enumerate(data["order"]):
        for slot in slots.tolist():
            plan, arm = divmod(slot, 8)
            name = f"batch-{plan}-{batch}-{arm}.npz"
            hashes[name] = _child(folder / name, data, (plan, arm, batch))
    return {
        "seal": digest,
        "raw": raw,
        "warm": 1,
        "main": len(hashes) - 1,
        "children": len(hashes),
        "captureFields": len(FIELDS),
        "fieldsPerChild": len(KEYS),
        "hashes": hashes,
    }


if __name__ == "__main__":
    print(
        json.dumps(compare(sys.argv[1], sys.argv[2]), sort_keys=True, allow_nan=False)
    )
