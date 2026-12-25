"""Check sealed Flow child records on host, without a model or any rerun."""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

FIELDS = (
    "bits",
    "strong",
    "sent",
    "orientation",
    "raw",
    "gate",
    "h42",
    "delta",
    "tail",
    "final",
    "amplitude",
    "post",
    "score",
    "soft",
    "change",
    "pending",
)
TIMING = ("ns", "peak", "baseline")
SEED = 985102
REPEATS = 3
BATCHES = 8
ARMS = 19


def schedule():
    # Reproduce flow_run.schedule without importing the GPU/CPU model stack.
    rng = np.random.default_rng(SEED)
    return np.array(
        [[rng.permutation(ARMS) for _ in range(BATCHES)] for _ in range(REPEATS)]
    )


def require(a, b, name):
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        raise ValueError(f"Stored batch mismatch in {name}")


def _record(path, expected):
    with np.load(path, allow_pickle=False) as record:
        if len(record.files) != len(expected) or set(record.files) != set(expected):
            raise ValueError(f"Unexpected fields in {path.name}")
        for name, value in expected.items():
            require(record[name], value, f"{path.name}/{name}")


def compare(folder, digest):
    folder = Path(folder)
    manifest = (folder / "flow.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != digest:
        raise ValueError("Flow manifest does not match commitment")
    meta = json.loads(manifest)
    if (
        meta["order_seed"] != SEED
        or meta["repeats"] != REPEATS
        or len(meta["arms"]) != ARMS
        or meta["repeatParity"] != sorted(FIELDS)
    ):
        raise ValueError("Unexpected Flow protocol")
    archive = (folder / "flow.npz").read_bytes()
    if hashlib.sha256(archive).hexdigest() != meta["raw"]:
        raise ValueError("Flow aggregate does not match commitment")
    with np.load(BytesIO(archive), allow_pickle=False) as stream:
        data = dict(stream)
    order = schedule()
    require(data["order"], order, "schedule")
    if any(data[k].shape[:2] != (ARMS, BATCHES) for k in FIELDS) or any(
        data[k].shape != (REPEATS, ARMS, BATCHES) or data[k].dtype != np.int64
        for k in TIMING
    ):
        raise ValueError("Invalid aggregate capture or timing axes")
    _record(folder / "warm.npz", {k: data[k][0, 0] for k in FIELDS})
    captures = resources = 0
    for r, run in enumerate(order):
        for b, permutation in enumerate(run):
            for j in permutation.tolist():
                expected = {k: data[k][r, j, b] for k in TIMING}
                if r == 0:
                    expected.update({k: data[k][j, b] for k in FIELDS})
                    expected["lengths"] = data["lengths"][1, b]
                    expected["briefLengths"] = data["briefLengths"][b]
                    if j == 1:
                        expected["grouped"] = data["shared"][b]
                    elif j == 10:
                        expected["grouped"] = data["shared"][b] | data["near"][b]
                        expected["enable"] = data["signal"][b] & ~data["numeric"][b]
                    captures += 1
                _record(folder / f"batch-{r}-{b}-{j}.npz", expected)
                resources += 1
    return {
        "seal": digest,
        "raw": meta["raw"],
        "warm": 1,
        "firstCaptures": captures,
        "resourceRecords": resources,
        "captureFields": len(FIELDS),
    }


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), sort_keys=True))
