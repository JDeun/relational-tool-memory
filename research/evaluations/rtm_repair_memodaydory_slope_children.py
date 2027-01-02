"""Verify on-host batch files against an already sealed aggregate without rerunning."""

import hashlib
import json
import sys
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
)
TIMING = ("ns", "peak", "baseline")


def require(a, b, name):
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        raise ValueError(f"Stored batch mismatch in {name}")


def compare(folder, digest):
    folder = Path(folder)
    manifest = folder / "devrun.json"
    archive = folder / "devrun.npz"
    raw = json.loads(manifest.read_text())["raw"]
    if (
        hashlib.sha256(manifest.read_bytes()).hexdigest() != digest
        or hashlib.sha256(archive.read_bytes()).hexdigest() != raw
    ):
        raise ValueError("Batch archive does not match commitment")
    with np.load(archive, allow_pickle=False) as stream:
        data = dict(stream)
    with np.load(folder / "warm.npz", allow_pickle=False) as warm:
        if set(warm.files) != set(FIELDS):
            raise ValueError("Unexpected warmup fields")
        for name in FIELDS:
            require(warm[name], data[name][0, 0], name)
    seen = 0
    for r, b, j in np.ndindex(3, 8, 11):
        path = folder / f"batch-{r}-{b}-{j}.npz"
        with np.load(path, allow_pickle=False) as rec:
            if r and set(rec.files) != set(TIMING):
                raise ValueError("Repeat schema changed")
            for key in TIMING:
                require(rec[key], data[key][r, j, b], key)
            if not r:
                for name in FIELDS:
                    require(rec[name], data[name][j, b], name)
                seen += 1
    return {
        "seal": digest,
        "raw": raw,
        "warm": 1,
        "firstCaptures": seen,
        "resourceRecords": seen * 3,
        "captureFields": len(FIELDS),
    }


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), sort_keys=True))
