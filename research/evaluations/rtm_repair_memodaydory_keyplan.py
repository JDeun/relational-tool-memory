"""Compile eight-read key choices using only observable mismatch histories."""

from fractions import Fraction as F
from functools import cache
from itertools import product
from operator import index

import numpy as np

_RATES = (F(0), F(1, 2), F(1))
_ERRORS = (F(1, 32), F(12, 32))
# The key hypothesis is relative to the starting key, never an absolute ID.
_WORLDS = tuple(product(_ERRORS, _RATES, (0, 1)))


@cache
def preference():
    """Exact probability the eight-round historical preference picked the valid key."""
    # The two sites are independent only conditional on the shared round.
    plus = minus = F(0)
    for error, rho in product(_ERRORS, _RATES):
        split = 2 * error * (1 - error)
        good = (1 - rho / 4) * split
        bad = (1 - rho) * split
        plus += good * (1 - bad) / 6
        minus += bad * (1 - good) / 6
    # Coefficients track valid minus invalid key disagreements, offset by round.
    mass = [F(1)]
    for _ in range(8):
        updated = [F(0)] * (len(mass) + 2)
        for i, p in enumerate(mass):
            updated[i] += p * minus
            updated[i + 1] += p * (1 - plus - minus)
            updated[i + 2] += p * plus
        mass = updated
    return sum(mass[9:]) + mass[8] / 2


@cache
def _likelihood(action, selected, bit):
    """Conditional likelihood of the next mismatch given this site's first reply."""
    result = []
    for error, rho, effective in _WORLDS:
        change = sum(_ERRORS) - error
        mismatch = change * (1 - error) + (1 - change) * error
        if action == 0:
            p = mismatch if bit else 1 - mismatch
        else:
            first = action - 1
            first_mass = mismatch if first else 1 - mismatch
            copied = rho / 4 if selected == effective else rho
            # Either order of a split has independent-cache mass e(1-e).
            split = (1 - copied) * error * (1 - error) / first_mass
            p = split if first != bit else 1 - split
        result.append(p)
    return tuple(result)


def _transition(state, action, bit):
    counts = list(state)
    if action:
        counts[action - 1] -= 1
        counts[1 + action + bit] += 1
    else:
        counts[bit] += 1
    return tuple(counts)


def compile_plan(table, belief):
    """Freeze the R9668 reader and three relative key policies in binary heaps."""
    action = np.zeros(256, dtype=np.int8)
    key = np.full((3, 256), -1, dtype=np.int8)
    flip = np.empty((256, 6), dtype=bool)
    # Persistence, independent replacement and reversal have masses 1/2,1/4,1/4.
    p = preference()
    historical = p / 2 + F(1, 8) + (1 - p) / 4

    def start(probability):
        return tuple((1 - probability if k else probability) / 6 for _, _, k in _WORLDS)

    def visit(node, state, weights):
        if node >= 256:
            values = np.asarray(belief[state], dtype=np.float64)
            if values.shape != (6,) or not ((0 <= values) & (values <= 1)).all():
                raise ValueError("Expected six terminal flip probabilities")
            flip[node - 256] = values > 0.5
            return
        a = index(table[state])
        if a not in (0, 1, 2) or (a and not state[a - 1]):
            raise ValueError("Infeasible cache read")
        action[node] = a
        if a:
            key[0, node] = 0
            for mode, mass in enumerate(weights, 1):
                # Equal posterior masses preserve the starting key.
                key[mode, node] = int(sum(mass[1::2]) > sum(mass[::2]))
        for bit in (0, 1):
            updated = []
            for mode, mass in enumerate(weights, 1):
                likelihood = _likelihood(a, int(key[mode, node]), bit)
                updated.append(
                    tuple(x * y for x, y in zip(mass, likelihood, strict=True))
                )
            visit(2 * node + bit, _transition(state, a, bit), updated)

    visit(1, (0,) * 5, (start(F(1, 2)), start(historical)))
    return {"action": action, "key": key, "flip": flip}
