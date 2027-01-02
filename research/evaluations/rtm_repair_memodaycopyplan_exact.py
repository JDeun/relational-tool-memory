"""Integer Bellman certificate for two objectives with unknown replica copying."""

from itertools import product
from math import lcm

import numpy as np
from rtm_repair_memodaycausedp_exact import _children
from rtm_repair_memodaypartial_exact import _SCALE, _masses, _pool
from rtm_repair_memodaytwincache_exact import best


def _spent(s):
    return sum(s) + sum(s[2:])


def _leaf(state, row, scale):
    """Absolute masses of twice the hits and scaled loss in each true world."""
    cells = _masses(state)
    d, *marked = _pool(cells)
    sizes = (32 - sum(state), *state)
    for n, h, observed in zip(sizes, marked, row, strict=True):
        if not n:
            continue
        p = h / d
        if not (
            0 <= observed <= 1
            and abs(observed - p) <= 1e-14
            and (observed > 0.5) == (2 * h > d)
            and (observed < 0.5) == (2 * h < d)
        ):
            raise ValueError(f"Incorrect posterior at {state}")
    values = []
    for i in (0, 2, 4):
        w, *flipped = _pool(cells[i : i + 2])
        hits = loss = 0
        for n, h, f in zip(sizes, marked, flipped, strict=True):
            # One joint reader in every world. A tie picks either sign equally.
            sign = (2 * h > d) - (2 * h < d)
            hits += n * (w + sign * (2 * f - w))
            loss += n * (f * (d - h) ** 2 + (w - f) * h**2)
        values.extend((hits, loss * (scale // d**2)))
    return tuple(values)


def check(states, actions, posterior):
    """Certify the full decision tables, then return 32-site expectations.

    Axes are original / hit-optimal / Brier-optimal policy, true copying
    probability 0 / 0.5 / 1, and source hits / summed binary Brier loss.
    """
    rows = [
        s
        for s in product(range(9), range(9), range(5), range(5), range(5))
        if _spent(s) <= 8
    ]
    if (
        states.dtype.kind not in "iu"
        or not np.array_equal(states, rows)
        or actions.dtype != np.int8
        or actions.shape != (3, len(rows))
        or posterior.dtype != np.float64
        or posterior.shape != (len(rows), 6)
    ):
        raise ValueError("Expected ordered states, three action rows and six beliefs")
    # All site draws share one integer scale. Clear the remaining squared
    # posterior denominators once, so every policy tie is exact.
    weights = {s: tuple(c[0] for c in _masses(s)) for s in rows}
    scale = lcm(*(sum(weights[s]) for s in rows if _spent(s) == 8)) ** 2
    values = {}
    for i in sorted(range(len(rows)), key=lambda j: -_spent(rows[j])):
        s = rows[i]
        if _spent(s) == 8:
            if np.any(actions[:, i] != -1):
                raise ValueError("Terminal policy must stop")
            values[s] = (_leaf(s, posterior[i], scale),) * 3
            continue

        candidates = {}
        for a, left, right in _children(s):
            if any(
                w != x + y
                for w, x, y in zip(
                    weights[s], weights[left], weights[right], strict=True
                )
            ):
                raise ArithmeticError("Ordered response masses fail to partition")
            # Child payoffs include the entire root-to-leaf likelihood.
            candidates[a] = tuple(
                tuple(x + y for x, y in zip(u, v, strict=True))
                for u, v in zip(values[left], values[right], strict=True)
            )
        picks = (
            best(s)[1],
            min(candidates, key=lambda a: (-sum(candidates[a][1][::2]), a)),
            min(candidates, key=lambda a: (sum(candidates[a][2][1::2]), a)),
        )
        if picks != tuple(actions[:, i]):
            raise ValueError(f"Incorrect action or tie resolution at {s}")
        values[s] = tuple(candidates[a][j] for j, a in enumerate(picks))

    # Each copying probability has two equally likely regimes.
    norm = 2 * _SCALE**32
    return np.array(
        [
            [value / (norm * (scale if k % 2 else 2)) for k, value in enumerate(row)]
            for row in values[(0,) * 5]
        ]
    ).reshape(3, 3, 2)
