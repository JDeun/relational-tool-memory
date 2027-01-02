"""FIN: intersect the state-error ball with its directional slab before OAR.

All methods have the same unmodified residual and one fixed read direction.
The reference states and redundant implementations audit the experiment only.
"""

import json
import math

import numpy as np
import rtm_repair_memodaydory_oar as oar
from rtm_repair_memodaydory_keel import BETA, DECAY, TOL, fixture, response
from rtm_repair_memodaydory_rib import gain, radius

SEEDS = range(993701, 993733)
TOKENS = (1, 2, 4, 8, 16, 32, 64)
METHODS = ("oar", "array", "fin")


def distances(s, a, e, z, kc, rad):
    """Extrema of ||x-u|| with ||u|| <= e, |u.w| <= z, |u.w-kc| <= rad.

    The unconstrained nearest and farthest points on the ball have known
    projections. Clamp those projections to the slab. At fixed projection
    the orthogonal section is a ball, so only a scalar distance remains.
    """
    if (
        not all(map(math.isfinite, (s, a, e, z, kc, rad)))
        or min(s, e, z, rad) < 0
        or abs(a) > s + TOL
    ):
        raise ValueError("Invalid projection geometry")
    lo = max(-e, -z, kc - rad)
    hi = min(e, z, kc + rad)
    if lo > hi + TOL:
        raise ArithmeticError("Empty projection slab")
    if lo > hi or not e:
        return max(0.0, s - e), s + e
    b = math.sqrt(max(0.0, (s - abs(a)) * (s + abs(a))))
    near = min(hi, max(lo, a * min(1.0, e / s) if s else 0.0))
    far = min(hi, max(lo, -e * a / s if s else 0.0))

    def tail(p):
        return math.sqrt(max(0.0, (e - p) * (e + p)))

    return math.hypot(a - near, max(0.0, b - tail(near))), math.hypot(
        a - far, b + tail(far)
    )


def _terms(k, r, axis, w, materialize):
    """Return norm, projection, first update and dropped norm/projection."""
    shift = axis @ k
    if materialize:
        x = r.copy()
        x[0] -= shift
        s = np.linalg.norm(x)
        dropped = BETA * (gain(s) * x - gain(np.linalg.norm(r)) * r)
        kept = dropped[0]
        dropped[0] = 0
        return s, x @ w, kept, np.linalg.norm(dropped), dropped @ w
    # Both vectors share their tail. No shifted or dropped array is needed.
    tail2 = r[1:] @ r[1:]
    tailw = r[1:] @ w[1:]
    x0 = r[0] - shift
    s = math.sqrt(tail2 + x0 * x0)
    g, base = gain(s), gain(math.sqrt(tail2 + r[0] * r[0]))
    scale = BETA * (g - base)
    return (
        s,
        x0 * w[0] + tailw,
        BETA * (g * x0 - base * r[0]),
        abs(scale) * math.sqrt(tail2),
        scale * tailw,
    )


class Forward(oar.Forward):
    def step(self, k, r, materialize=False):
        oar._unit(k)
        if r.shape != self.w.shape or not np.isfinite(r).all():
            raise ValueError("Invalid residual")
        s, a, kept, norm, bw = _terms(k, r, self.axis, self.w, materialize)
        kc = k @ self.center
        near, far = distances(s, a, self.e, self.z, kc, self.radius)
        low, high = gain(far), gain(near)
        mid = (low + high) / 2
        g = gain(s)

        def shift(c):
            return bw + BETA * (c - g) * a

        self.axis += kept * k
        self.center += (shift(mid) - BETA * mid * kc) * k
        self.radius = max(
            radius(self.radius, 1 - BETA * c, BETA * abs((c - mid) * (a - kc)))
            for c in (low, high)
        )
        # Both original bounds use the *unrestricted* gain interval.
        left, right = gain(s + self.e), gain(max(0.0, s - self.e))
        self.e = radius(self.e, 1 - BETA * left**3, norm)
        self.z = min(
            self.e,
            max(radius(self.z, 1 - BETA * c, abs(shift(c))) for c in (left, right)),
        )
        if not (
            np.isfinite(self.center).all()
            and np.isfinite(self.axis).all()
            and math.isfinite(self.e + self.z + self.radius)
        ):
            raise ArithmeticError("Nonfinite FIN state")
        return low, high


def replay(buffer, keys, values, t, initial):
    """Overwrite the original state in place with at most vector-sized scratch."""
    buffer.fill(0)
    if initial is not None:
        buffer[:, 0] = initial
    scratch = np.empty(buffer.shape[1], dtype=buffer.dtype)
    for i in range(t):
        buffer *= DECAY
        for k, v in zip(keys[i], values[i], strict=True):
            step = response(v - buffer.T @ k, "soft")
            for row, factor in zip(buffer, k, strict=True):
                np.multiply(step, factor, out=scratch)
                scratch *= BETA
                row += scratch


def _verify_replay(base, oracle, sample, t, q, w, baseline, effect, total):
    u, keys, values, *_ = sample
    before = base.copy()  # audit only, never used to restore the buffer
    replay(base, keys, values, t, u)
    intervened = q @ base @ w
    errors = {
        "maxInterventionStateError": np.max(np.abs(base - oracle)),
        "maxTotalError": abs(intervened - total),
        "maxEffectError": abs((intervened - baseline) - effect),
    }
    replay(base, keys, values, t, None)
    errors["maxRestoredStateError"] = np.max(np.abs(base - before))
    errors["maxRestoredReadError"] = abs(q @ base @ w - baseline)
    if not all(err <= TOL for err in errors.values()):
        raise ArithmeticError("In-place replay failed")
    return errors


def single(sample, t):
    u, keys, values, queries, directions = sample
    if not 0 < t <= len(keys):
        raise ValueError("Unknown endpoint")
    q, w = queries[t - 1], directions[t - 1]
    oar._unit(q)
    d, f = len(u), len(w)
    states = {"oar": oar.Forward(u, w), "array": Forward(u, w), "fin": Forward(u, w)}
    base = np.zeros((d, f))
    oracle = base.copy()
    oracle[:, 0] = u
    discrepancy = 0.0
    for i in range(t):
        if keys[i].shape != (3, d) or values[i].shape != (3, f):
            raise ValueError("Expected three updates per token")
        base *= DECAY
        oracle *= DECAY
        for state in states.values():
            state.decay()
        for k, v in zip(keys[i], values[i], strict=True):
            r = v - base.T @ k
            changed = v - oracle.T @ k
            actual = gain(np.linalg.norm(changed))
            states["oar"].step(k, r)
            bounds = []
            for name in ("array", "fin"):
                lo, hi = states[name].step(k, r, name == "array")
                if not lo - TOL <= actual <= hi + TOL:
                    raise ArithmeticError("Actual gain outside FIN")
                bounds.append((lo, hi))
            base += BETA * np.outer(k, response(r, "soft"))
            oracle += BETA * np.outer(k, response(changed, "soft"))
            for state in states.values():
                err = oracle - base
                err[:, 0] -= state.axis
                ew = err @ w
                if not (
                    np.linalg.norm(err) <= state.e + TOL
                    and np.linalg.norm(ew) <= state.z + TOL
                    and np.linalg.norm(ew - state.center) <= state.radius + TOL
                ):
                    raise ArithmeticError("State outside bound")
            a, b = states["array"], states["fin"]
            discrepancy = max(
                discrepancy,
                np.linalg.norm(a.axis - b.axis),
                np.linalg.norm(a.center - b.center),
                abs(a.radius - b.radius),
                abs(a.e - b.e),
                abs(a.z - b.z),
                abs(b.e - states["oar"].e),
                abs(b.z - states["oar"].z),
                *(abs(x - y) for x, y in zip(*bounds, strict=True)),
            )
            if not discrepancy <= TOL:
                raise ArithmeticError("Scalar and array paths disagree")
    intervals = {key: state.interval(q) for key, state in states.items()}
    effect, total, baseline = q @ (oracle - base) @ w, q @ oracle @ w, q @ base @ w
    results = {}
    for task, ref, offset in (("effect", effect, 0.0), ("total", total, baseline)):
        results[task] = {
            key: oar._decision(ref, pred + offset, bound)
            for key, (pred, bound) in intervals.items()
        }
        if results[task]["fin"][0] != results[task]["array"][0]:
            raise ArithmeticError("Certification mismatch")
    # One physical verification covers all methods and both reads. Standalone
    # per-method replay costs below never assume this cross-method sharing.
    audit = {}
    if any(not row[0] for table in results.values() for row in table.values()):
        audit = _verify_replay(base, oracle, sample, t, q, w, baseline, effect, total)
    return t, d, f, results, float(discrepancy), audit


def aggregate(records):
    full = sum(3 * t * f for t, _, f, *_ in records)
    steps = sum(3 * t for t, *_ in records)
    actual = [row for row in records if row[-1]]
    out = {
        "count": len(records),
        "fullColumns": full,
        "sketchColumns": steps,
        "maxPathDiscrepancy": max(row[4] for row in records),
        "auditReplay": {
            "endpoints": len(actual),
            "tokensIncludingRestoration": sum(2 * row[0] for row in actual),
            "columnsIncludingRestoration": sum(6 * row[0] * row[2] for row in actual),
            **{
                key: float(max(row[-1][key] for row in actual))
                for key in (actual[0][-1] if actual else {})
            },
        },
    }
    for task in ("effect", "total"):
        table = out[task] = {}
        for name in METHODS:
            rows = [row[3][task][name] for row in records]
            missed = [rec for rec, res in zip(records, rows, strict=True) if not res[0]]
            extra = sum(3 * t * f for t, _, f, *_ in missed)
            tokens = sum(t for t, *_ in missed)
            table[name] = {
                "certified": len(rows) - len(missed),
                "fallback": len(missed),
                "wrongIfForced": sum(row[1] for row in rows),
                "meanBound": math.fsum(row[2] for row in rows) / len(rows),
                "meanAbsError": math.fsum(row[3] for row in rows) / len(rows),
                "maxAbsError": max(row[3] for row in rows),
                "replayTokens": tokens,
                "replayColumns": extra,
                "replayKeyValueScalars": sum(3 * t * (d + f) for t, d, f, *_ in missed),
                "hybridColumns": steps + extra,
                "replayTokensWithRestore": 2 * tokens,
                "hybridColumnsWithRestore": steps + 2 * extra,
            }
    out["improved"] = (
        out["effect"]["fin"]["certified"] > out["effect"]["oar"]["certified"]
        and out["total"]["fin"]["certified"] >= out["total"]["oar"]["certified"]
    )
    return out


def storage(t, d, f):
    """Logical FP64 sizes. Scratch item sizes are not a simultaneous peak."""
    return {
        "base": d * f,
        "fullDifference": d * f,
        "fin": 2 * d + 3,
        "oar": 2 * d + 3,
        "queryAndDirection": d + f,
        "initialWriteForReplay": d,
        "savedBaseRead": 1,
        "extraStateForReplay": 0,
        "optionalReplayKeysAndValues": 3 * t * (d + f),
        "scratch": {
            "keyUpdate": d,
            "residual": f,
            "arrayOnlyShifted": f,
            "arrayOnlyDropped": f,
            "replayRow": f,
            "replayResponse": f,
        },
    }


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
