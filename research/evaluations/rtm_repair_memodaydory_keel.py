"""KEEL: exact and one-column propagation of a synthetic GDP intervention.

The direct difference update receives the shared base residual, never the
intervened state. The best rank-one approximation is a retrospective SVD
reference. The single-column method is causal and uses no SVD.
"""

import json
import math

import numpy as np

SEEDS = range(993401, 993409)
TOKENS = (1, 2, 4, 8, 16, 32)
MODES = ("fixed", "soft", "projected")
DECAY = 0.95
BETA = 0.8
TOL = 1e-10


def fixture(seed, tokens=32, d=64, f=32):
    """Return u[d], k[t,3,d], v[t,3,f], q[t,d], w[t,f], in draw order."""
    rng = np.random.Generator(np.random.PCG64(seed))

    def unit(*shape):
        x = rng.standard_normal(shape)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    u = unit(d)
    k = unit(tokens, 3, d)
    v = rng.standard_normal((tokens, 3, f)) / math.sqrt(f)
    q = unit(tokens, d)
    w = unit(tokens, f)
    return u, k, v, q, w


def response(r, mode):
    """Materialized reference update for either of the two states."""
    if mode == "fixed":
        return r
    if mode == "soft":
        return r / math.sqrt(1 + r @ r)
    if mode == "projected":
        value = r.copy()
        value[0] /= math.sqrt(1 + r[0] ** 2)
        return value
    raise ValueError(mode)


def _gain(r, mode):
    if mode == "fixed":
        return 1.0
    if mode == "soft":
        return 1 / math.sqrt(1 + r @ r)
    if mode == "projected":
        gain = np.ones_like(r)
        gain[0] = 1 / math.sqrt(1 + r[0] ** 2)
        return gain
    raise ValueError(mode)


def direct_step(delta, key, r, mode):
    """Transport D and add the outer product from changing the gain.

    For projected, gains multiply columns individually. A scalar gain
    suffices for fixed and soft.
    """
    shift = delta.T @ key
    g = _gain(r, mode)
    changed = _gain(r - shift, mode)
    return delta + BETA * np.outer(key, (changed - g) * r - changed * shift)


def axis_step(axis, key, r, mode):
    """Propagate the first column, assuming zero change elsewhere."""
    shift = axis @ key
    if mode == "fixed":
        diff = -shift
    elif mode in ("projected", "soft"):
        other = r[1:] @ r[1:] if mode == "soft" else 0.0
        before = r[0]
        after = before - shift
        diff = after / math.sqrt(1 + other + after**2) - before / math.sqrt(
            1 + other + before**2
        )
    else:
        raise ValueError(mode)
    return axis + BETA * diff * key


def _column(x, width):
    result = np.zeros((len(x), width), dtype=np.float64)
    result[:, 0] = x
    return result


def _endpoint(delta, direct, axis, q, w):
    left, singular, right = np.linalg.svd(delta, full_matrices=False)
    rank_one = singular[0] * np.outer(left[:, 0], right[0])
    full = q @ delta
    norm = np.linalg.norm(delta)
    effect = full @ w
    out = {
        "rank": int((singular > TOL).sum()),
        "deltaNorm": float(norm),
        "readNorm": float(np.linalg.norm(full)),
        "effectAbs": abs(float(effect)),
    }
    for name, estimate in (
        ("rank1", rank_one),
        ("axis", _column(axis, delta.shape[1])),
        ("direct", direct),
    ):
        error = np.linalg.norm(delta - estimate)
        read = q @ estimate
        out[name + "FroError"] = float(error)
        if norm == 0:
            raise ArithmeticError("Undefined relative error for zero intervention")
        out[name + "RelativeFroError"] = float(error / norm)
        out[name + "ReadError"] = float(np.linalg.norm(read - full))
        out[name + "EffectError"] = abs(float(read @ w - effect))
        out[name + "SignMismatch"] = int(np.sign(read @ w) != np.sign(effect))
    return out


def trajectory(sample, mode, checkpoints=TOKENS):
    """Compare all three methods with identical per-token decay and inputs."""
    u, keys, values, queries, directions = sample
    base = np.zeros((len(u), values.shape[-1]), dtype=np.float64)
    modified = _column(u, base.shape[1])
    direct = modified.copy()
    axis = u.copy()
    endpoints = {}
    peak_direct = peak_axis = 0.0
    steps = 0
    for t, (ks, vs) in enumerate(zip(keys, values, strict=True), start=1):
        base *= DECAY
        modified *= DECAY
        direct *= DECAY
        axis *= DECAY
        for key, value in zip(ks, vs, strict=True):
            r = value - base.T @ key
            r_modified = value - modified.T @ key
            direct = direct_step(direct, key, r, mode)
            axis = axis_step(axis, key, r, mode)
            base += BETA * np.outer(key, response(r, mode))
            modified += BETA * np.outer(key, response(r_modified, mode))
            delta = modified - base
            direct_error = float(np.abs(delta - direct).max())
            axis_error = float(np.abs(delta - _column(axis, base.shape[1])).max())
            if not math.isfinite(direct_error + axis_error):
                raise ArithmeticError("Nonfinite propagation")
            if direct_error > TOL or (mode != "soft" and axis_error > TOL):
                raise ArithmeticError("Exact propagation failed")
            peak_direct = max(peak_direct, direct_error)
            peak_axis = max(peak_axis, axis_error)
            steps += 1
        if t in checkpoints:
            endpoints[t] = _endpoint(
                delta, direct, axis, queries[t - 1], directions[t - 1]
            )
    if set(endpoints) != set(checkpoints):
        raise ValueError("Unobserved checkpoint")
    return {
        "steps": steps,
        "maxDirectAbsError": peak_direct,
        "maxAxisAbsError": peak_axis,
        "endpoints": endpoints,
    }


def _reduce(rows):
    summary = {"count": len(rows)}
    for key in rows[0]:
        xs = [row[key] for row in rows]
        if key.endswith("Mismatch"):
            summary[key] = sum(xs)
        else:
            summary[key] = {
                "min": min(xs),
                "mean": math.fsum(xs) / len(xs),
                "max": max(xs),
            }
    return summary


def summarize(trials):
    times = list(trials[0]["endpoints"])
    combined = [trial["endpoints"][t] for trial in trials for t in times]
    return {
        "updates": sum(trial["steps"] for trial in trials),
        "maxDirectAbsError": max(x["maxDirectAbsError"] for x in trials),
        "maxAxisAbsError": max(x["maxAxisAbsError"] for x in trials),
        "pooled": _reduce(combined),
        "byToken": {
            t: _reduce([trial["endpoints"][t] for trial in trials]) for t in times
        },
    }


def main():
    samples = [fixture(seed) for seed in SEEDS]
    result = {
        mode: summarize([trajectory(sample, mode) for sample in samples])
        for mode in MODES
    }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
