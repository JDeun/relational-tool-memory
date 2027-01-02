"""SHOOT: compare residual gates, exact innovation histories and fixed reversal.

No checkpoint, panel or fitted reader. A dense reconstruction of the history
is made solely to audit each intermediate state, never to advance a gate.
"""

import json
import math

import numpy as np

SEED = 993111
LENGTHS = (4, 12, 32)
TRIALS = 16
MODES = ("fixed", "strong", "soft")
TOL = 1e-10


def gate(residual, mode):
    if mode == "fixed":
        return residual
    denom = 1.0 + residual @ residual
    if mode == "strong":
        return residual / denom
    if mode == "soft":
        return residual / math.sqrt(denom)
    raise ValueError("Unknown residual gate")


def update(state, key, value, beta, mode):
    residual = value - key @ state
    return state + np.outer(key, beta * gate(residual, mode)), residual


class History:
    """Store one key and one scaled innovation per update with its decay."""

    def __init__(self, capacity, d, v):
        self.keys = np.empty((capacity, d), dtype=np.float64)
        self.values = np.empty((capacity, v), dtype=np.float64)
        self.weights = np.empty(capacity, dtype=np.float64)
        self.count = 0

    def tick(self, decay):
        self.weights[: self.count] *= decay

    def read(self, query):
        n = self.count
        dots = self.keys[:n] @ query
        return (dots * self.weights[:n]) @ self.values[:n]

    def append(self, key, value, beta, mode):
        residual = value - self.read(key)
        n = self.count
        self.keys[n] = key
        self.values[n] = beta * gate(residual, mode)
        self.weights[n] = 1.0
        self.count += 1
        return residual

    def materialize_for_audit(self):
        n = self.count
        return self.keys[:n].T @ (self.weights[:n, None] * self.values[:n])


def reverse(keys, values, query, beta, decay):
    """Fixed-beta reverse read of an endpoint, with no access to forward state."""
    q = query.copy()
    y = np.zeros(values.shape[-1], dtype=np.float64)
    for t in reversed(range(len(keys))):
        for j in (2, 1, 0):
            key = keys[t, j]
            factor = beta * (key @ q)
            y += factor * values[t, j]
            q -= factor * key
        q *= decay
    return y / math.sqrt(len(q))


def _error(x, y):
    delta = float(np.max(np.abs(x - y)))
    if not math.isfinite(delta):
        raise ArithmeticError("Nonfinite comparison")
    return delta


def compare(keys, values, queries, mode, beta=0.8, decay=0.95):
    """Read after tokens T/2 and T. Return errors only, not the raw arrays."""
    keys, values, queries = (
        np.asarray(a, dtype=np.float64) for a in (keys, values, queries)
    )
    if keys.ndim != 3 or values.ndim != 3 or not 0 <= beta <= 1 or not 0 < decay <= 1:
        raise ValueError("Invalid update inputs")
    length, steps, d = keys.shape
    width = values.shape[-1]
    if (
        length < 2
        or length % 2
        or steps != 3
        or min(d, width) < 1
        or values.shape[:2] != (length, steps)
        or queries.shape != (2, d)
        or not all(np.isfinite(x).all() for x in (keys, values, queries))
        or not np.allclose(np.linalg.norm(keys, axis=-1), 1, atol=1e-12, rtol=0)
        or not np.allclose(np.linalg.norm(queries, axis=-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected unit keys and two unit queries")
    state = np.zeros((d, width), dtype=np.float64)
    history = History(length * steps, d, width)
    state_error = residual_error = read_error = 0.0
    errors = []
    for t in range(length):
        state *= decay
        history.tick(decay)
        state_error = max(state_error, _error(state, history.materialize_for_audit()))
        for j in range(steps):
            key = keys[t, j]
            value = values[t, j]
            state, residual = update(state, key, value, beta, mode)
            other = history.append(key, value, beta, mode)
            residual_error = max(residual_error, _error(residual, other))
            state_error = max(
                state_error, _error(state, history.materialize_for_audit())
            )
        if t + 1 in (length // 2, length):
            q = queries[len(errors)]
            result = (q @ state) / math.sqrt(d)
            expanded = history.read(q) / math.sqrt(d)
            read_error = max(read_error, _error(result, expanded))
            static = reverse(keys[: t + 1], values[: t + 1], q, beta, decay)
            errors.append(np.abs(static - result))
    differences = np.stack(errors)
    worst = float(differences.max())
    if not math.isfinite(worst):
        raise ArithmeticError("Nonfinite reverse comparison")
    return {
        "maxStateError": state_error,
        "maxResidualError": residual_error,
        "maxReadError": read_error,
        "reverseMeanAbsError": float(differences.mean()),
        "reverseMaxAbsError": worst,
        "reverseChanged": worst > TOL,
        "reverseMidChanged": bool(differences[0].max() > TOL),
        "reverseEndChanged": bool(differences[1].max() > TOL),
        "expandedExact": max(residual_error, state_error, read_error) <= TOL,
    }


def local_rate(residual, beta, mode):
    """Local state derivative at unit key, g=1 and fixed value v=residual."""
    denom = 1.0 + residual**2
    slopes = {"fixed": 1.0, "strong": (1 - residual**2) / denom**2, "soft": denom**-1.5}
    theoretical = 1 - beta * slopes[mode]

    def step(x):
        state = np.array([[x]], dtype=np.float64)
        y, _ = update(state, np.ones(1), np.array([residual]), beta, mode)
        return float(y[0, 0])

    h = 2.0**-18
    numerical = (step(h) - step(-h)) / (2 * h)
    return {
        "analytic": theoretical,
        "central": numerical,
        "absError": abs(numerical - theoretical),
    }


def _rates():
    grid = {}
    for name, r in (
        ("zero", 0.0),
        ("one", 1.0),
        ("sqrt3", math.sqrt(3)),
        ("ten", 10.0),
    ):
        for b in (0.0, 0.5, 1.0):
            grid[f"{name}/{b:g}"] = {mode: local_rate(r, b, mode) for mode in MODES}
    center = {mode: local_rate(math.sqrt(3), 0.8, mode) for mode in MODES}
    worst = max(
        case["absError"] for row in [*grid.values(), center] for case in row.values()
    )
    return {
        "grid": grid,
        "sqrt3Beta08": center,
        "maxDerivativeError": worst,
        "passed": worst <= TOL
        and abs(center["strong"]["analytic"] - 1.1) <= TOL
        and abs(center["soft"]["analytic"] - 0.9) <= TOL,
    }


def _summary(records):
    return {
        "situations": len(records),
        **{
            k: max(r[k] for r in records)
            for k in (
                "maxStateError",
                "maxResidualError",
                "maxReadError",
                "reverseMaxAbsError",
            )
        },
        "expandedExact": all(r["expandedExact"] for r in records),
        "reverseMeanAbsError": math.fsum(r["reverseMeanAbsError"] for r in records)
        / len(records),
        **{
            k: sum(r[k] for r in records)
            for k in ("reverseChanged", "reverseMidChanged", "reverseEndChanged")
        },
    }


def verify():
    rng = np.random.default_rng(SEED)

    def unit(shape):
        x = rng.standard_normal(shape)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    by_length = {}
    overall = {mode: [] for mode in MODES}
    for length in LENGTHS:
        rows = {mode: [] for mode in MODES}
        for _ in range(TRIALS):
            keys = unit((length, 3, 64))
            queries = unit((2, 64))
            values = rng.standard_normal((length, 3, 32)) / math.sqrt(32)
            for mode in MODES:
                rows[mode].append(compare(keys, values, queries, mode))
        by_length[str(length)] = {k: _summary(v) for k, v in rows.items()}
        for mode in MODES:
            overall[mode].extend(rows[mode])
    rates = _rates()
    passed = rates["passed"] and all(
        group["fixed"]["reverseChanged"] == 0
        and all(arm["expandedExact"] for arm in group.values())
        for group in by_length.values()
    )
    return {
        "seed": SEED,
        "tolerance": TOL,
        "situations": len(LENGTHS) * TRIALS,
        "byLength": by_length,
        "overall": {k: _summary(v) for k, v in overall.items()},
        "local": rates,
        "passed": passed,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True, allow_nan=False))
