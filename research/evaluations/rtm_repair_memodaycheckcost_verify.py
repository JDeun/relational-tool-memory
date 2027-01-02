"""R9105. Check the bound against a separate integer recursion and closed forms."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaycheckcost_measure as data
from rtm_repair_memodaydoublecheck_verify import _bellman


def verify(raw, summary):
    eq = np.testing.assert_array_equal
    rng = np.random.default_rng(910301)
    eq(raw["order"], np.stack([rng.permutation(4) for _ in range(9)]))
    eq(raw["verified"], np.full((9, 4), 1536))
    if not np.all(raw["initial"] > 0):
        raise ValueError("Missing initialization")
    previous = np.zeros(2)
    for order, ticks in zip(raw["order"], raw["ticks"], strict=True):
        for a in order:
            begin, end = ticks[a].T
            if not ((begin >= previous) & (end > begin)).all():
                raise ValueError("Timers overlap")
            previous = end
    ms = np.sort(raw["ticks"][..., 1] - raw["ticks"][..., 0], axis=0)[4] / 1e6
    eq(summary["ms"], ms)
    exact = np.empty((3, 2, 4), object)
    for ix in np.ndindex(exact.shape):
        exact[ix] = Fraction(
            int(summary["numerator"][ix]), int(summary["denominator"][ix])
        )
    eq(exact.astype(float), summary["risk"])
    for h, p in enumerate(map(Fraction, data.base.RATES)):
        if exact[h, 0, 1] != 0 or exact[h, 1, 1] != 112 * p * (1 - p):
            raise ValueError("All-group sharing risk mismatch")
        if any(e != 56 * p for e in exact[h, :, 2]):
            raise ValueError("Individual repair risk mismatch")
        # If one of the first seven sites changes, checking the second address
        # leaves exactly one group unseen in a common regime.
        # A first change in the last draw cannot be confirmed; seven peers
        # in that group are then left with their old direction.
        last = (1 - p) ** 7
        if exact[h, 0, 3] != 8 * p * (1 - last) + 7 * p * last:
            raise ValueError("Confirmation risk mismatch")
    expected = exact.sum(1) / 2
    eq(expected.astype(float), summary["expected"])
    optimal = Fraction(_bellman((0,) * 8)[0], 2 * 4**9)
    if expected[0, 0] != optimal:
        raise ValueError("Not the finite-horizon optimum")
    eq(
        summary["bound"],
        expected[0, 1] - optimal < 2 and expected[0, 3] - optimal < Fraction(1, 2),
    )
    eq(summary["faster"], ms[3, 0] < ms[0, 0] and ms[3, 1] / ms[0, 1] <= 0.8)
    return {
        "optimum": np.array([optimal.numerator, optimal.denominator]),
        "relative": 1 - ms[3] / ms[0],
        "reproduced": np.asarray(True),
    }


def report():
    return {
        "run": 9105,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9093, 9103, 9104)],
        "layout": "Numerator and denominator of optimal expected loss. Fractional time saved by the one-confirmation rule, wall then CPU.",
    }, verify(data.read(9103), data.read(9104))


if __name__ == "__main__":
    data.io.save(data.file(9105, "verify"), *report())
