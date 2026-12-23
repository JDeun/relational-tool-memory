"""R9104. Integrate over every eight-answer inspection path using rational weights."""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_memodaycheckcost_measure as data
from rtm_repair_memodaydoublecheck_policy import index, inspect


def outcomes(table, arm):
    groups = np.arange(64).reshape(8, 8)
    # Every group and site is exchangeable. The stored prior bits are subtracted
    # before inference, so the all-zero historical orientation suffices here.
    past = np.zeros(64, int)
    for bits in product((0, 1), repeat=8):
        seq = iter(bits)
        result, events = inspect(past, groups, table, lambda _i, s=seq: next(s), arm)
        if len({i for i, _ in events}) != 8 or any(
            result[i] != v for i, v in events
        ):
            raise ValueError("Checked sites must be distinct and corrected")
        changes = sum(bits)
        wrong_if_unchanged = int(result.sum()) - changes
        yield 1, changes, 8 - changes, 0, wrong_if_unchanged, 56 - wrong_if_unchanged
        seen = {}
        for i, v in events:
            if seen.setdefault(i // 8, v) != v:
                break
        else:
            wrong = sum(
                np.count_nonzero(result[groups[k]] != v) for k, v in seen.items()
            )
            unknown = [j for j in range(8) if j not in seen]
            positive = int(result[groups[unknown]].sum())
            yield (
                0,
                sum(seen.values()),
                len(seen) - sum(seen.values()),
                int(wrong),
                positive,
                len(unknown) * 8 - positive,
            )


def integrate(plan):
    risk = np.empty((3, 2, 4), dtype=object)
    risk.fill(Fraction(0))
    mass = risk.copy()
    table = index(plan)
    for a in range(4):
        for r, on, off, fixed, positive, negative in outcomes(table, a):
            for h, p in enumerate(map(Fraction, data.base.RATES)):
                weight = p**on * (1 - p) ** off
                mass[h, r, a] += weight
                risk[h, r, a] += weight * (fixed + positive * (1 - p) + negative * p)
    if not (mass == 1).all():
        raise ValueError("Missing path probability")
    return risk


def report():
    raw = data.read(9103)
    risk = integrate(data.base.read(9093))
    avg = risk.sum(1) / 2
    advantage = avg - avg[:, :1]
    ms = np.median(np.diff(raw["ticks"], axis=-1)[..., 0], axis=0) / 1e6
    out = {
        "risk": risk.astype(float),
        "numerator": np.vectorize(lambda v: v.numerator)(risk),
        "denominator": np.vectorize(lambda v: v.denominator)(risk),
        "expected": avg.astype(float),
        "gain": advantage.astype(float),
        "ms": ms,
        "bound": np.asarray(advantage[0, 1] < 2 and advantage[0, 3] < Fraction(1, 2)),
        "faster": np.asarray(ms[3, 1] <= 0.80 * ms[0, 1] and ms[3, 0] < ms[0, 0]),
    }
    return {
        "run": 9104,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9093, 9103)],
        "layout": "Exact expected site errors by true rate, shared vs independent, policy. Execution in ms by policy then elapsed vs CPU.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(9104, "score"), *report())
