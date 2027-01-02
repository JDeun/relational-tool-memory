"""R7497. Freeze display-level evidence and the candidate actions without targets."""

import numpy as np
import rtm_repair_memopos_data as src
from rtm_repair_memobind_policy import choose

io, PINS = src.io, src.PINS
REG = "0b804ef50f42aded947d78cd336c01fa9775164a"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolimit-{label}.json"


DEST = file(7497, "policy")


def compare_reads(r):
    x = r["logits"]
    if x.shape != (13, 2, 1024, 2) or not np.isfinite(x).all():
        raise ValueError("Changed display pairs")
    x = x.astype(float)
    ab = x[..., 0] - x[..., 1]
    gap = ab[..., ::2] - ab[..., 1::2]
    signs = choose(np.stack([ab[4], ab[1] - ab[0]]).reshape(2, 2, 512, 2))
    p, d = signs
    cert = (p[..., 0] * p[..., 1] == -1) & (p == d).all(-1)
    choices = choose(np.stack([gap[4], gap[1] - gap[0], gap[1], gap[0]], -1))
    if (cert & (choices[..., 0] != choices[..., 1])).any():
        raise ValueError("Inconsistent sign certificate")

    def reorder(a):
        return a.swapaxes(0, 1).reshape(32, 2, 2, 2, 2, 2, *a.shape[2:])

    return reorder(choices), reorder(cert)


def policy(d, raw, z):
    if (
        len(raw) != 2
        or d["gate"].shape != (2, 32, 2, 2, 2)
        or d["gate"].dtype.kind != "b"
    ):
        raise ValueError("Unexpected gate")
    choice, cert = [
        np.stack(x) for x in zip(*(compare_reads(r) for r in raw), strict=True)
    ]
    if not np.array_equal(choice, z["paths"][..., [5, 0, 7, 1]]):
        raise ValueError("Not the same locked paths")
    return {"choice": choice, "gate": d["gate"], "certified": cert}


def report():
    d = io.load(src.DEST, PINS[7488])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7489)]
    z = io.load(src.file(7491, "policy"), PINS[7491])
    return {
        "run": 7497,
        "registration": REG,
        "sources": [PINS[n] for n in (7488, 7489, 7490, 7491)],
        "layout": "Ungated prewrite, change, full and off. Sufficient sign agreement on two displays excludes zero signs.",
    }, policy(d, raw, z)


if __name__ == "__main__":
    io.save(DEST, *report())
