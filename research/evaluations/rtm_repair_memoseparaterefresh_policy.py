"""R7960. Replace only the rechecked slot's audit history on a call."""

import numpy as np
import rtm_repair_memoseparaterisk_policy as parent

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "aa924ad750b7924eeb199a327994ab75e3b74261"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoseparaterefresh-{label}.json"
    )


DEST = file(7960, "policy")
NAMES = (*parent.NAMES, "random")


def profile(i, j):
    return np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1)).astype(np.int8)


def policy(x):
    i, j = np.indices((13, 13)).reshape(2, -1)
    k = np.arange(13)
    use = np.maximum(i, j)[:, None] > k
    before = profile(i, j)
    np.testing.assert_array_equal(use, x["use"])
    np.testing.assert_array_equal(before, x["profile"])
    after = np.stack((profile(k, j[:, None]), profile(i[:, None], k)), -1)
    return {"use": use, "before": before, "after": after}


def report():
    return {
        "run": 7960,
        "registration": REG,
        "sources": [PINS[7954]],
        "policies": NAMES,
        "layout": "Reuse R7954 decisions. On use only, set the profile to after[i*13+j,k,slot] even if the fresh value was unchanged. Otherwise preserve before[i*13+j]. Equal tickets for the fifth rule on the same call mask.",
    }, policy(io.load(parent.DEST, PINS[7954]))


if __name__ == "__main__":
    io.save(DEST, *report())
