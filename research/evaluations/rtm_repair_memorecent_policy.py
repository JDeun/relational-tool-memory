"""R7647. Freeze how to place the second verification after old and recent audits."""

import numpy as np
import rtm_repair_memoaux_data as src
from rtm_repair_memodepend_policy import decide as covariance
from rtm_repair_memodepend_policy import execute

io, PINS = src.io, src.PINS
REG = "c665ca3b5c2beca2eb7041a73b4fa751afc3b916"
ENV = ("clustered", "dispersed", "independent")
POLICIES = (
    "discount",
    "recent",
    "pool",
    "old covariance",
    "recent covariance",
    "random quarter",
    "after mismatch",
    "third after match",
    "oracle",
)
# Bit packing left=2 and right=1. No current labels enter the inference model.
MASS = np.asarray([[54, 6, 6, 14], [42, 18, 18, 2], [45, 15, 15, 5]], np.int64)
HYP = np.asarray([[70, 5, 5, 20], [51, 24, 24, 1]], np.int64)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorecent-{label}.json"


DEST = file(7647, "policy")


def histories():
    history = np.array(list(np.ndindex(4, 4, 4, 4)))
    mass = MASS[:, history].prod(-1)
    if not (mass.sum(1) == 80**4).all():
        raise ValueError("Invalid history mass")
    return history, mass


def decide(history):
    if (
        history.ndim != 2
        or history.shape[1] != 4
        or not np.isin(history, range(4)).all()
        or history.dtype.kind not in "iu"
    ):
        raise ValueError("Four paired audits required")
    high, low = HYP[:, history].prod(-1)

    # For unnormalized posterior weights U and V compare (20U+V)/(100*(U+V)) with 1/16.
    def action(u, v):
        a = u[:, None] * high
        b = v[:, None] * low
        return 1 + np.sign(16 * (20 * a + b) - 100 * (a + b))

    equal = np.ones_like(high)
    counts = (history[:, :, None] == np.arange(4)).sum(1)
    c = covariance(counts)
    return np.stack(
        np.broadcast_arrays(
            action(3 * high + low, high + 3 * low),
            action(equal, equal),
            action(high, low),
            c[:, None],
            c[None, :],
        ),
        axis=-1,
    ).astype(np.int8)


def policy(d):
    h, mass = histories()
    repeat = execute(src.factories())
    if (
        not np.array_equal(repeat, d["runs"][:, :, 0])
        or (repeat[:, :, 1] == repeat[:, :, 2]).any()
    ):
        raise ValueError("Inconsistent historical response")
    return {
        "history": h,
        "historyMass": mass,
        "preferMismatch": decide(h),
        "repeat": repeat,
        "mass": MASS.copy(),
        "hypotheses": HYP.copy(),
        "names": np.asarray(POLICIES),
    }


def report():
    d = io.load(src.DEST, PINS[7641])
    return {
        "run": 7647,
        "registration": REG,
        "sources": [PINS[7641]],
        "environments": ENV,
        "layout": "256 old by 256 recent paired audit histories. Five history-based rules stored as twice the probability of checking on mismatch. Past calls only.",
    }, policy(d)


if __name__ == "__main__":
    io.save(DEST, *report())
