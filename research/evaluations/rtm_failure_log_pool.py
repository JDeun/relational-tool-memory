"""R5818. Bound the value of sharing ambiguous diagnostics before paid state checks."""

import numpy as np
import rtm_failure_log_orientation as single

REG = "12dad5394279a7a21a637deef40bd63c73d0eef8"
SOURCE = "fb40ee37a756ec97b9e8174bbf667def1370964752daf865e85346121a2b9bc4"
DEST = single.DEST.with_name("rtm-autoresearch-5818-failure-log-pool.json")
EPS = 2e-13


def initial(grid):
    """Bayes risk of one case. Integrate its own evidence exactly once."""
    mass, prior = single.population()
    out = np.zeros_like(grid)
    e, t, c = prior.T
    for i, q in enumerate(grid):
        for a in (0.25 + 0.5 * q, 0.75 - 0.5 * q):
            u, v, w = e * a, t * (1 - a), c * (1 - a)
            z = u + v + w
            skip = (u * (v + w) + w * (u + v)) / (2 * z)
            past = single.task.FEE * z + v * w / (2 * (v + w))
            current = single.task.FEE * z + u * v / (2 * (u + v))
            out[i] += mass @ np.minimum(skip, np.minimum(past, current))
    return out


def transition(grid):
    """Integrate a chord and the excess of one adjacent secant over it."""
    size = len(grid) - 1
    mass, prior = single.population()
    a = prior @ single.likelihood(1, 1)
    p = np.concatenate([a, 1 - a])
    mass = np.tile(mass, 2)
    chord = np.zeros((size + 1, size + 1))
    gap = np.zeros_like(chord)
    for i, q in enumerate(grid):
        evidence = q * p + (1 - q) * (1 - p)
        weight = mass * evidence
        x = np.clip(size * (q * p / evidence), 0, size)
        left = np.minimum(x.astype(int), size - 1)
        t = x - left

        def total(j, y):
            return np.bincount(j, weights=y, minlength=size + 1)

        chord[i] = total(left, weight * (1 - t)) + total(left + 1, weight * t)
        # Use the left extension near the left endpoint, right near the right.
        # Boundary intervals have only one outside nontrivial neighboring chord.
        use_left = (left > 0) & ((t <= 0.5) | (left == size - 1))
        center = np.where(use_left, left, left + 1)
        gap[i] = total(center, weight * np.where(use_left, t, 1 - t))
    np.testing.assert_allclose(chord.sum(-1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(chord @ grid, grid, rtol=0, atol=1e-12)
    return chord, gap


def solve(size, limit):
    if size < 2 or limit < 1:
        raise ValueError("Need at least two intervals and one observation")
    grid = np.linspace(0, 1, size + 1)
    chord, gap = transition(grid)
    # At a node v is the exact value of applying the Bayes operator to
    # the previous concave piecewise-linear approximation. That operator
    # preserves concavity (perspective of a concave function). Thus adjacent
    # secant excess bounds interpolation error for this approximation.
    # Propagate prior error separately by sup-norm nonexpansiveness.
    v = initial(grid)
    lo, hi = [v.copy()], [v.copy()]
    error = 0.0
    for n in range(2, limit + 1):
        curvature = np.zeros_like(v)
        curvature[1:-1] = -np.diff(v, n=2)
        if curvature.min() < -EPS:
            raise ArithmeticError("Chord concavity lost")
        excess = gap @ np.maximum(curvature, 0)
        v = chord @ v
        floor = v - n * EPS
        cap = v + error + excess + n * EPS
        floor[[0, -1]] = cap[[0, -1]] = lo[0][[0, -1]]
        lo.append(floor)
        hi.append(np.minimum(hi[-1], cap))
        error += excess.max()
    lower, upper = np.stack(lo), np.stack(hi)
    if not (lower <= upper + EPS).all():
        raise ArithmeticError("Invalid envelope")
    return grid, lower, upper


def report():
    saved = single.task.load(single.DEST, SOURCE)
    grid, lower, upper = solve(1000, 64)
    columns = np.rint(np.array(single.Q) * 1000).astype(int)
    np.testing.assert_allclose(
        lower[0, columns], saved["costs"][:, 3], atol=1e-12, rtol=0
    )
    n = np.arange(1, 65)
    paid = single.risk(1, 1) + single.task.FEE / n
    lo = lower[:, columns].T
    hi = upper[:, columns].T
    decision = np.where(paid + EPS < lo, 1, np.where(paid - EPS > hi, 0, -1))
    idx = np.array(single.COUNTS) - 1
    return (
        {
            "run": 5818,
            "registration": REG,
            "source": SOURCE,
            "q": single.Q,
            "counts": single.COUNTS,
            "decision": decision[:, idx].tolist(),
            "blindOrderLower": lo[2, idx].tolist(),
            "blindOrderUpper": hi[2, idx].tolist(),
            "paid": paid[idx].tolist(),
            "maxWidth": float(np.max(hi - lo)),
            "unresolved": int((decision == -1).sum()),
            "preference": [(n[row == 1]).tolist() for row in decision],
            "passed": bool(decision[2, 3] == 0),
            "axes": "lower and upper=count 1..64,prior grid; decision=q,count 1..64; 1 check, 0 pool, -1 unresolved; paid=known order plus fee/count",
            "numericalSlackPerStep": EPS,
        },
        {
            "grid": grid,
            "lower": lower,
            "upper": upper,
            "paid": paid,
            "decision": decision,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    single.task.save(DEST, *report())
