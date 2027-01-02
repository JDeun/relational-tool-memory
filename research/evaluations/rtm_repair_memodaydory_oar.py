"""OAR: online enclosures for one prespecified GDP output direction.

The forward state never sees the comparison ledger or the exact intervention.
Column and storage counts are analytical, not timing or measured memory.
"""

import json
import math

import numpy as np
import rtm_repair_memodaydory_rib as rib
from rtm_repair_memodaydory_keel import BETA, DECAY, TOL, fixture, response

SEEDS = range(993601, 993633)
TOKENS = (1, 2, 4, 8, 16, 32, 64)
METHODS = ("direction", "reverse", "forward")


def _unit(vector):
    if vector.ndim != 1 or not abs(np.linalg.norm(vector) - 1) <= 1e-12:
        raise ValueError("Expected a finite unit vector")


class Forward:
    """First-column sketch and a ball enclosing (true difference - sketch) @ w."""

    def __init__(self, u, w):
        _unit(u)
        _unit(w)
        self.w = w.copy()
        self.axis = u.copy()
        self.center = np.zeros_like(u)
        self.e = self.z = self.radius = 0.0

    def decay(self):
        self.axis *= DECAY
        self.center *= DECAY
        self.e *= DECAY
        self.z *= DECAY
        self.radius *= DECAY

    def step(self, k, r):
        _unit(k)
        if r.shape != self.w.shape or not np.isfinite(r).all():
            raise ValueError("Invalid shared residual")
        x = r.copy()
        x[0] -= self.axis @ k
        s = np.linalg.norm(x)
        g = rib.gain(s)
        low, high = rib.gain(s + self.e), rib.gain(max(0, s - self.e))
        mid = (low + high) / 2
        dropped = BETA * (g * x - rib.gain(np.linalg.norm(r)) * r)
        self.axis += k * dropped[0]
        dropped[0] = 0
        xw, bw, kc = x @ self.w, dropped @ self.w, k @ self.center

        def shift(c):
            return bw + BETA * (c - g) * xw

        # For a fixed previous error the transported vector is affine in
        # the unknown gain. Its distance from the new center is convex.
        self.center += k * (shift(mid) - BETA * mid * kc)
        self.radius = max(
            rib.radius(self.radius, 1 - BETA * c, BETA * abs((c - mid) * (xw - kc)))
            for c in (low, high)
        )
        self.e = rib.radius(self.e, 1 - BETA * low**3, np.linalg.norm(dropped))
        self.z = min(
            self.e,
            max(rib.radius(self.z, 1 - BETA * c, abs(shift(c))) for c in (low, high)),
        )
        if not (
            np.isfinite(self.axis).all()
            and np.isfinite(self.center).all()
            and math.isfinite(self.radius + self.e + self.z + s)
        ):
            raise ArithmeticError("Nonfinite forward state")

    def interval(self, q):
        _unit(q)
        mu = q @ self.center
        lo = max(-self.z, mu - self.radius)
        hi = min(self.z, mu + self.radius)
        if lo > hi + TOL:
            raise ArithmeticError("Disjoint forward bounds")
        return (q @ self.axis) * self.w[0] + (lo + hi) / 2, max(0, (hi - lo) / 2)


def _decision(reference, estimate, bound):
    error = abs(reference - estimate)
    if not math.isfinite(error + bound) or bound < 0 or error > bound + TOL:
        raise ArithmeticError("Invalid score enclosure")
    fixed = abs(estimate) > bound + TOL
    wrong = np.sign(estimate) != np.sign(reference)
    if fixed and wrong:
        raise ArithmeticError("Incorrect certification")
    return int(fixed), int(wrong), float(bound), float(error)


def single(sample, t):
    u, keys, values, queries, directions = sample
    if not 0 < t <= len(keys):
        raise ValueError("Invalid read point")
    q, w = queries[t - 1], directions[t - 1]
    _unit(q)
    d, f = len(u), len(w)
    online = Forward(u, w)
    ledger = rib.Sketch(u, w, "first")
    base = np.zeros((d, f))
    oracle = base.copy()
    oracle[:, 0] = u
    for i in range(t):
        if keys[i].shape != (3, d) or values[i].shape != (3, f):
            raise ValueError("Expected exactly three updates per token")
        online.decay()
        ledger.decay()
        base *= DECAY
        oracle *= DECAY
        for k, v in zip(keys[i], values[i], strict=True):
            r = v - base.T @ k
            online.step(k, r)
            ledger.step(k, r)
            base += BETA * np.outer(k, response(r, "soft"))
            oracle += BETA * np.outer(k, response(v - oracle.T @ k, "soft"))
            err = oracle - base
            err[:, 0] -= online.axis
            ew = err @ w
            if not (
                np.linalg.norm(err) <= online.e + TOL
                and np.linalg.norm(ew) <= online.z + TOL
                and np.linalg.norm(ew - online.center) <= online.radius + TOL
                and np.linalg.norm(online.axis - ledger.a[:, 0]) <= TOL
                and abs(ledger.z - online.z) <= TOL
            ):
                raise ArithmeticError("State enclosure or RIB comparison failed")
    intervals = ledger.intervals(q)
    intervals["forward"] = online.interval(q)
    results = {}
    for task, ref, offset in (
        ("effect", q @ (oracle - base) @ w, 0.0),
        ("total", q @ oracle @ w, q @ base @ w),
    ):
        results[task] = {
            name: _decision(ref, intervals[name][0] + offset, intervals[name][1])
            for name in METHODS
        }
    return t, d, f, results


def storage(t, d, f):
    """Logical FP64 scalar counts per single endpoint, no audit arrays.

    The first basis axis is implicit. Scratch lists useful vector sizes,
    not simultaneous allocations or NumPy temporaries. Keeping a copy of
    the input for replay is optional if the source can be reread.
    """
    return {
        "base": d * f,
        "fullDifference": d * f,
        "queryAndDirection": d + f,
        "initialWriteForReplay": d,
        "optionalReplayKeysAndValues": 3 * t * (d + f),
        "fallbackFullState": d * f,
        "direction": d + 2,
        "forward": 2 * d + 3,
        "reverse": d + 2 + 3 * t * (d + 3),
        "reverseLedgerOnly": 3 * t * (d + 3),
        "scratch": {
            "reverseQuery": d,
            "residual": f,
            "shifted": f,
            "dropped": f,
            "keyUpdate": d,
        },
    }


def aggregate(records):
    full = sum(3 * t * f for t, _, f, _ in records)
    skim = sum(3 * t for t, *_ in records)
    out = {"count": len(records), "fullColumns": full, "sketchColumns": skim}
    for task in ("effect", "total"):
        table = out[task] = {}
        for name in METHODS:
            rows = [(t, d, f, *res[task][name]) for t, d, f, res in records]
            replay = [(t, d, f) for t, d, f, fixed, *_ in rows if not fixed]
            extra = sum(3 * t * f for t, _, f in replay)
            table[name] = {
                "certified": len(rows) - len(replay),
                "fallback": len(replay),
                "wrongIfForced": sum(row[4] for row in rows),
                "meanBound": math.fsum(row[5] for row in rows) / len(rows),
                "meanAbsError": math.fsum(row[6] for row in rows) / len(rows),
                "maxAbsError": max(row[6] for row in rows),
                "replayTokens": sum(t for t, _, _ in replay),
                "replayKeyValueScalars": sum(3 * t * (d + f) for t, d, f in replay),
                "replayColumns": extra,
                "hybridColumns": skim + extra,
            }
    out["improved"] = bool(
        out["effect"]["forward"]["certified"] > out["effect"]["direction"]["certified"]
        and out["total"]["forward"]["certified"]
        >= out["total"]["direction"]["certified"]
    )
    return out


def report():
    rows = []
    for seed in SEEDS:
        sample = fixture(seed, tokens=64)
        rows.extend(single(sample, t) for t in TOKENS)
    return {
        "seeds": len(SEEDS),
        "pooled": aggregate(rows),
        "byToken": {t: aggregate([x for x in rows if x[0] == t]) for t in TOKENS},
        "storageScalars": {t: storage(t, 64, 32) for t in TOKENS},
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
