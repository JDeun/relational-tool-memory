"""R7629. Freeze verification decisions based on previous paired failures only."""

import numpy as np
import rtm_repair_memojoin_data as src
import rtm_repair_memojoin_policy as base

io, PINS = src.io, src.PINS
REG = "b56f9b3dfbfbebf03f418f52426d9658d4882b4a"
ENV = ("clustered", "exclusive", "independent")
POLICIES = (
    "audit",
    "none",
    "once",
    "both",
    "random quarter",
    "after mismatch",
    "third after match",
    "oracle",
)
# Order of history flags follows (left,right) in np.ndindex(2,2).
MASS = np.array([[56, 4, 4, 16], [40, 20, 20, 0], [45, 15, 15, 5]], dtype=np.int64)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodepend-{label}.json"


DEST = file(7629, "policy")


def counts():
    # Each index is one pair of audit flags for an unrelated old incident.
    h = np.array(list(np.ndindex(4, 4, 4, 4)))
    n = (h[:, :, None] == np.arange(4)).sum(1)
    w = MASS[:, h].prod(2)
    if not (w.sum(1) == 80**4).all():
        raise ArithmeticError("Invalid total history mass")
    return n, w


def decide(n):
    if n.ndim != 2 or n.shape[1] != 4 or (n < 0).any() or not (n.sum(1) == 4).all():
        raise ValueError("Four paired audits required")
    return (1 + np.sign(n[:, 0] * n[:, 3] - n[:, 1] * n[:, 2])).astype(np.int64)


def execute(items):
    # Never call the query inputs for a correction.
    def probe(pair, past):
        return (repr(past), *(repr(f(*past)) for f in pair))

    return np.asarray(
        [[probe(pair, a), probe(pair, b)] for _, pair, a, _, b, _ in items]
    )


def policy(d):
    n, weights = counts()
    toward = decide(n)
    repeat = execute(src.factories())
    if (
        not np.array_equal(repeat, d["runs"][:, :, 0])
        or (repeat[:, :, 1] == repeat[:, :, 2]).any()
    ):
        raise ValueError("Inconsistent repeat or indistinguishable old record")
    return {
        "occurrences": n,
        "historyMass": weights,
        "preferMismatch": toward,
        "repeat": repeat,
        "mass": MASS.copy(),
        "names": np.asarray(POLICIES),
    }


def report():
    d = io.load(src.DEST, PINS[7623])
    x = io.load(base.DEST, PINS[7626])
    if x["vote"].shape != (2, 32, 8, 4, 14):
        raise ValueError("Unexpected pairing")
    return {
        "run": 7629,
        "registration": REG,
        "sources": [PINS[7623], PINS[7626]],
        "environments": ENV,
        "layout": "Four old paired incidents. Counts 00,01,10,11. Twice the probability of checking on mismatch, else check on match with probability one third. Actual repeats on past inputs only.",
    }, policy(d)


if __name__ == "__main__":
    io.save(DEST, *report())
