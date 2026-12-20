"""R6359. Integer-weight verification of the strict shared-history threshold."""

from fractions import Fraction

import numpy as np
import rtm_repair_dual_reuse as reuse

trust = reuse.trust
verify = trust.verify
PINS = trust.PINS
io = trust.io
DEST = trust.data.file(6359, "exact")


def masses():
    # Exact binary state path weights. Transition denominators 25, emissions 5.
    table = np.zeros((64, 2), np.int64)
    outcome = np.arange(128)
    for env in range(3):
        for states in np.ndindex(*(2,) * 7):
            prob = 1
            for i in range(1, 7):
                jump = (0, 3, 25 * int(i == 4))[env]
                prob *= jump if states[i] != states[i - 1] else 25 - jump
            if not prob:
                continue
            weights = np.full(128, prob, dtype=np.int64)
            for i, bit in enumerate(states):
                weights *= np.where((outcome >> (6 - i)) % 2 == bit, 4, 1)
            table += weights.reshape(64, 2)
    if table.sum() != 3 * 2 * 25**6 * 5**7:
        raise ValueError("Lost probability mass")
    return table


def strict(value):
    return -1 if value <= 0 else value.denominator // value.numerator + 1


def counts(z, topic, cases, mass):
    # Count first probes of the high-risk operation exactly over all paths.
    result = np.zeros(z.shape[:-3], dtype=np.int64)
    for who in range(2):
        axis = topic[:, None] ^ cases[:, 1 - who]
        hits = z == axis[..., None]
        result += hits.sum((-3, -2)) @ mass[:, who]
    return result


def report():
    a = io.load(trust.data.DEST, PINS[6347])
    s = io.load(verify.score.DEST, PINS[6354])
    z = io.load(trust.DEST, PINS[6357])
    r = io.load(reuse.DEST, PINS[6358])
    raw = io.load(trust.policy.DEST, PINS[6352])
    mass = masses()
    law = io.load(trust.policy.previous.ex.dev.DEST, PINS[6311])["law"].mean(0)
    np.testing.assert_allclose(mass / mass.sum(), law, rtol=0, atol=1e-14)
    total = int(mass.sum()) * 48 * 4 * 4
    targets = np.empty_like(r["first"])
    exact = np.empty_like(r["values"])
    saved = np.empty(r["values"].shape, dtype=np.int64)
    # h=(1/2+7/10)/2, l=(1/8+11/50)/2, h-l=171/400.
    slope = Fraction(171, 400)
    for i, n in enumerate((0, 1, 2)):
        grid = z["choice"][i]
        for b in range(2):
            observed = raw["choice"][..., np.arange(64) ^ b]
            np.testing.assert_array_equal(grid[b, 0], observed)
            np.testing.assert_array_equal(grid[b, 3], raw["choice"])
        count = counts(grid, s["topic"], a["cases"], mass)
        saved[i] = (4 - n) * count[0] + n * count[1]
        exact[i] = 0.4 + float(slope) * saved[i] / total
        for index in np.ndindex(targets.shape[1:]):
            vector = saved[(i, slice(None), *index)]
            change = Fraction(int(vector[3] - max(vector[:3])), total) * slope
            number = strict(change)
            if number > 0 and not ((number - 1) * change <= 1 < number * change):
                raise ArithmeticError("Strict threshold")
            targets[(i, *index)] = number
    np.testing.assert_array_equal(targets, r["first"])
    np.testing.assert_allclose(exact, r["values"], atol=1e-13, rtol=0)
    return {
        "run": 6359,
        "registration": trust.REG,
        "sources": [PINS[k] for k in (6311, 6347, 6352, 6354, 6357, 6358)],
        "layout": "Integer-weight state and observation enumeration for the fixed actions. Denominator includes four corruption weights, 48 reports and four linkages. No rounding of the strict threshold.",
    }, {
        "mass": mass,
        "hits": saved,
        "total": np.array(total),
        "first": targets,
        "error": abs(exact - r["values"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
