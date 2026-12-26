"""RIB: certify one sign without reconstructing every value column.

Each endpoint gets its own frozen value read direction. State differences
are stored only in an orthonormal basis. The reverse variant additionally
records keys and three scalars per substep. Full states audit the bounds
and never enter them except through the common unmodified residual.
"""

import json
import math

import numpy as np
from rtm_repair_memodaydory_keel import (
    BETA,
    DECAY,
    SEEDS,
    TOKENS,
    TOL,
    fixture,
    response,
)

AXES = ("first", "two", "matched", "eight")
BOUND = ("sum", "energy", "direction", "reverse")
TASKS = ("effect", "total")


def radius(e, h, b):
    """Maximize e² - t² + (h t + b)² over 0 <= t <= e."""
    if e < 0 or b < 0 or not 0 <= h <= 1:
        raise ValueError("Invalid energy bound")
    t = e if h == 1 else min(e, h * b / (1 - h * h))
    return math.hypot(math.sqrt(max(0, (e - t) * (e + t))), h * t + b)


def basis(mode, w):
    if mode not in AXES or len(w) < 2:
        raise ValueError("Unknown projection")
    size = {"first": 1, "two": 2, "matched": 2, "eight": 8}[mode]
    v = np.eye(len(w), min(size, len(w)))
    if mode == "matched":
        col = w.copy()
        col[0] = 0
        n = np.linalg.norm(col)
        if n > 0:
            v[:, 1] = col / n
    return v


def gain(t):
    return 1 / math.sqrt(1 + t * t)


class Sketch:
    def __init__(self, u, w, mode):
        self.basis = basis(mode, w)
        self.a = np.zeros((len(u), self.basis.shape[1]))
        self.a[:, 0] = u
        self.w = w
        self.total = self.e = self.z = 0.0
        self.history = []

    def decay(self):
        self.a *= DECAY
        self.total *= DECAY
        self.e *= DECAY
        self.z *= DECAY

    def step(self, k, r):
        # Compute the update that would arise if the current sketch were exact.
        x = r - self.basis @ (self.a.T @ k)
        s = float(np.linalg.norm(x))
        g = gain(s)
        delta = BETA * (g * x - gain(np.linalg.norm(r)) * r)
        kept = self.basis.T @ delta
        dropped = delta - self.basis @ kept
        self.a += np.outer(k, kept)
        self.total += np.linalg.norm(dropped)

        low, high = gain(s + self.e), gain(max(0, s - self.e))
        # f has minimum derivative bounded below by low**3 on the segment.
        self.e = radius(self.e, 1 - BETA * low**3, np.linalg.norm(dropped))
        xw = x @ self.w
        bw = dropped @ self.w

        def shift(c):
            return bw + BETA * (c - g) * xw

        # Split the directional transport at the midpoint of the gain interval.
        center = (low + high) / 2
        spread = BETA * (high - low) / 2 * (abs(xw) + self.z)
        self.history.append((k.copy(), BETA * center, shift(center), spread))
        # For fixed previous error, its next squared norm is convex in the
        # unknown gain, so it suffices to consider the two endpoints.
        z = max(radius(self.z, 1 - BETA * c, abs(shift(c))) for c in (low, high))
        self.z = min(self.e, z)

    def reverse(self, q):
        if len(self.history) % 3:
            raise ValueError("Expected complete tokens")
        a = q.copy()
        mu = width = 0.0
        for idx, (k, beta, shift, spread) in enumerate(reversed(self.history), 1):
            dot = a @ k
            mu += dot * shift
            width += abs(dot) * spread
            a -= beta * dot * k
            if idx % 3 == 0:
                a *= DECAY
        return mu, width

    def intervals(self, q):
        est = (q @ self.a) @ (self.basis.T @ self.w)
        mu, width = self.reverse(q)
        lower = max(-self.z, mu - width)
        upper = min(self.z, mu + width)
        if lower > upper + TOL:
            raise ArithmeticError("Disjoint error enclosures")
        return {
            "sum": (est, self.total),
            "energy": (est, self.e),
            "direction": (est, self.z),
            "reverse": (est + (upper + lower) / 2, max(0, (upper - lower) / 2)),
        }


def single(sample, t, mode):
    u, keys, values, queries, directions = sample
    if not 0 < t <= len(keys):
        raise ValueError("Unknown read point")
    q, w = queries[t - 1], directions[t - 1]
    if max(abs(np.linalg.norm(x) - 1) for x in (u, q, w)) > 1e-12:
        raise ValueError("Unit initial write and read required")
    base = np.zeros((len(u), len(w)))
    full = base.copy()
    full[:, 0] = u
    sk = Sketch(u, w, mode)
    for i in range(t):
        if len(keys[i]) != 3 or len(values[i]) != 3:
            raise ValueError("Three updates required per token")
        base *= DECAY
        full *= DECAY
        sk.decay()
        for k, v in zip(keys[i], values[i], strict=True):
            if abs(np.linalg.norm(k) - 1) > 1e-12:
                raise ValueError("Expected unit key")
            r = v - base.T @ k
            sk.step(k, r)
            # The following full path is an independent correctness oracle.
            full += BETA * np.outer(k, response(v - full.T @ k, "soft"))
            base += BETA * np.outer(k, response(r, "soft"))
            err = full - base - sk.a @ sk.basis.T
            if (
                not np.isfinite(err).all()
                or np.linalg.norm(err) > min(sk.total, sk.e) + TOL
                or np.linalg.norm(err @ w) > sk.z + TOL
            ):
                raise ArithmeticError("State bound violated")
    intervals = sk.intervals(q)
    checks = {}
    for task, reference, offset in (
        ("effect", q @ (full - base) @ w, 0.0),
        ("total", q @ full @ w, q @ base @ w),
    ):
        decisions = {}
        for name, (est, bound) in intervals.items():
            val = est + offset
            err = abs(reference - val)
            if not math.isfinite(err + bound) or err > bound + TOL:
                raise ArithmeticError("Output bound violated")
            fixed = abs(val) > bound + TOL
            bad = np.sign(val) != np.sign(reference)
            if fixed and bad:
                raise ArithmeticError("Incorrectly certified read")
            decisions[name] = (int(fixed), int(bad), float(bound))
        checks[task] = decisions
    return t, sk.a.shape[1], len(w), checks


def aggregate(records):
    full = sum(3 * t * f for t, _, f, _ in records)
    sketch = sum(3 * t * m for t, m, _, _ in records)
    result = {"count": len(records), "fullColumns": full, "sketchColumns": sketch}
    for task in TASKS:
        table = result[task] = {}
        for name in BOUND:
            rows = [(3 * t * f, *x[task][name]) for t, _, f, x in records]
            fixed = sum(c for _, c, _, _ in rows)
            table[name] = {
                "certified": fixed,
                "fallback": len(rows) - fixed,
                "wrongIfForced": sum(b for _, _, b, _ in rows),
                "hybridColumns": sketch + sum(cost for cost, c, _, _ in rows if not c),
                "meanBound": math.fsum(b for *_, b in rows) / len(rows),
            }
    return result


def report():
    samples = [fixture(s) for s in SEEDS]
    result = {}
    for mode in AXES:
        rows = [single(sample, t, mode) for sample in samples for t in TOKENS]
        result[mode] = {
            "pooled": aggregate(rows),
            "byToken": {t: aggregate([x for x in rows if x[0] == t]) for t in TOKENS},
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
