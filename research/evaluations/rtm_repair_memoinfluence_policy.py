"""R7453. Freeze responses to removing older evidence, using observed executions only."""

import numpy as np
import rtm_repair_memolearn_policy as base
from rtm_repair_memorecheck_policy import priority

io, PINS = base.io, base.PINS
REG = "21b562691e0c04f173f93e4243a1ff6e118f65e3"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoinfluence-{label}.json"


DEST = file(7453, "policy")


def inputs():
    return io.load(base.src.DEST, PINS[7447]), io.load(base.DEST, PINS[7450])


def directions(gap):
    return np.where(abs(gap) <= 1e-12, 0, np.sign(gap)).astype(np.int8)


def dispatch(v, phi):
    if (
        v.shape != (2, 32, 2, 2, 13)
        or not np.isin(v, [-1, 0, 1]).all()
        or phi.shape[:3] != (32, 3, 2)
    ):
        raise ValueError("Incomplete capture")
    read = np.empty((2, 32, 2, 2, 2, 2), np.int8)
    ignore = np.empty((2, 32, 2, 2, 2), np.int8)
    q = phi[:, 2, 0] - phi[:, 2, 1]
    ignore[..., 0] = v[..., 10]
    for probe in range(2):
        b = phi[:, 1, probe]
        ignore[..., probe, 1] = directions(2 * (q * b).sum(1))[:, None]
        for old in range(2):
            a = phi[:, 0, old]
            read[..., old, probe, 0] = v[..., probe, 5 if old == probe else 9]
            read[..., old, probe, 1] = directions((q * (a + b)).sum(1))[:, None]
            if old == probe:
                np.testing.assert_array_equal(
                    read[..., old, probe, 1], v[..., probe, 2]
                )
    return read, ignore


def freeze(d, f):
    read, ignore = dispatch(f["votes"], d["testPhi"])
    grid = (0.05, 0.2, 0.35)
    return {
        "read": read,
        "ignore": ignore,
        "sim": priority(d["runs"][:, :2]),
        "groups": np.arange(32).reshape(4, 8).T,
        "env": np.array([(a, b) for a in grid for b in grid]),
        "bars": np.array([0.01, 0.01, 0.01]),
        "passed": f["passed"],
    }


def report():
    return {
        "run": 7453,
        "registration": REG,
        "sources": [PINS[n] for n in (7447, 7450)],
        "layout": "Model, item, language, observed old key (read only), observed probe key, internal or cosine. Compare read and ignore under the observed keys, one language at a time.",
    }, freeze(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
