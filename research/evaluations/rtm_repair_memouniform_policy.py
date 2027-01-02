"""R7653. Condition only on the direction of dependence in recent audits."""

import numpy as np
import rtm_repair_memoceiling_policy as prior

io, PINS = prior.io, prior.PINS
REG = "e60da63433d4d3e0e2b1921c4f042bbbdd89c313"
METHODS = ("independence cutoff", "two regime cutoff", "uniform")
HISTORY = np.array(list(np.ndindex(4, 4, 4, 4)))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memouniform-{label}.json"


DEST = file(7653, "policy")


def cutoff(score, weights):
    if (
        score.shape != weights.shape
        or score.ndim != 1
        or weights.dtype.kind != "i"
        or np.min(weights) <= 0
        or weights.sum() % 4
    ):
        raise ValueError("Require integer audit mass")
    need = int(weights.sum() // 4)
    for value in np.unique(score)[::-1]:
        eq = score == value
        count = int(weights[eq].sum())
        if need <= count:
            den = count
            num = np.where(score > value, den, eq * need)
            if int(num @ weights) * 4 != den * int(weights.sum()):
                raise ArithmeticError("Incorrect null allocation")
            return num, den, value, need
        need -= count
    raise ArithmeticError("No cutoff found")


def monotone(num):
    a = num.reshape((4,) * 4)
    for axis in range(4):
        b = np.moveaxis(a, axis, 0)
        if (np.minimum(b[0], b[3]) < np.maximum(b[1], b[2])).any():
            raise ValueError("Mass shift can decrease action")


def policy(z):
    score = np.array([1, -3, -3, 9])[HISTORY].sum(1)
    prob = np.array([9, 3, 3, 1])[HISTORY].prod(1)
    num, den, value, need = cutoff(score, prob)
    monotone(num)
    older = z["action"][..., 2]
    np.testing.assert_array_equal(older, np.broadcast_to(older[0, 0], older.shape))
    return {
        "action": np.column_stack([num / den, older[0, 0], np.full(256, 0.25)]),
        "score": score,
        "null": prob,
        "numerator": num,
        "denominator": np.array(den),
        "boundary": np.array([value, need, den]),
        "names": np.array(METHODS),
    }


def report():
    return {
        "run": 7653,
        "registration": REG,
        "sources": [PINS[7650]],
        "layout": "Actions by recent history and method. Rational partial allocation on one score level under independent errors.",
    }, policy(io.load(prior.DEST, PINS[7650]))


if __name__ == "__main__":
    io.save(DEST, *report())
