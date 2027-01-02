"""R7485. Separate the signed movement of the readout from the original preference."""

import numpy as np
import rtm_repair_memobind_data as src
from rtm_repair_memobind_policy import choose, gap

io, PINS = src.io, src.PINS
REG = "6a992adcc0ac605caa12170f6601ca08a1b0394d"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodelta-{label}.json"


DEST = file(7485, "policy")
METHODS = (
    "delta",
    "full",
    "prewrite",
    "external delta",
    "cosine",
    "wrong delta",
    "omit delta",
    "restore delta",
    "external full",
)


def margins(r, fixed):
    x = r["logits"]
    if (
        x.shape != (10, 2, 1024, 2)
        or fixed.shape != (32, 2)
        or not np.array_equal(x[0, 0], x[0, 1])
    ):
        raise ValueError("Unpaired baseline")
    a = gap(x.reshape(10, 2, 32, 2, 2, 2, 2, 2, 2)).transpose(0, 2, 3, 4, 5, 6, 1)
    off = a[0]
    cos = np.broadcast_to(fixed[:, None, None, None, None, :], off.shape)
    y = np.stack(
        (
            a[2] - off,
            a[2],
            a[4],
            a[3] - off,
            cos,
            a[7] - off,
            a[8] - off,
            a[9] - off,
            a[3],
        ),
        axis=-1,
    )
    if not np.isfinite(y).all():
        raise ValueError("Invalid margins")
    return y, off


def policy(z, raw):
    if (
        len(raw) != 2
        or z["gates"].shape != (2, 32, 2, 2, 2, 5)
        or z["gates"].dtype.kind != "b"
    ):
        raise ValueError("Invalid gate")
    rows = [margins(r, z["fixed"]) for r in raw]
    y, off = (np.stack(t) for t in zip(*rows, strict=True))
    paths = choose(y)
    if not np.array_equal(paths[..., 0], paths[..., 7]):
        raise ValueError("Restoration moved a residual")
    votes = np.where(
        z["gates"][..., 0, None, None, None], paths, choose(off)[..., None]
    )
    if not np.array_equal(votes[..., [1, 2, 4, 8]], z["votes"][..., [0, 5, 4, 6]]):
        raise ValueError("Prior choices changed")
    return {
        "methods": np.asarray(METHODS),
        "margins": y,
        "base": off,
        "paths": paths,
        "votes": votes,
    }


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7476)]
    z = io.load(src.file(7478, "policy"), PINS[7478])
    return {
        "run": 7485,
        "registration": REG,
        "sources": [PINS[n] for n in (7476, 7477, 7478)],
        "layout": "Same frozen source gate. Always-on and conditional answers. Methods residual, full, prewrite, external residual, fixed, conflicting, omitted, restored and full external.",
    }, policy(z, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
