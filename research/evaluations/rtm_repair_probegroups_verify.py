"""R6966. Integer group likelihoods and direct enumeration of affine actions."""

from math import comb

import numpy as np
import rtm_repair_probegroups_policy as src
import rtm_repair_probequality_law as law
import rtm_repair_relaytest_data as data_src
import rtm_repair_relaytest_verify as tickets

io, PINS = data_src.io, data_src.PINS
DEST = src.file(6966, "verify")
SIZES = (1, 2, 4, 8, 16, 32, 64)
ROWS = sum(comb(64 // g + g, g) for g in SIZES)


def group(g):
    """Polynomial coefficients for one group. The denominator is shared."""
    if g not in SIZES:
        raise ValueError("Unexpected group size")

    def independent(negative):
        counts = [1]
        for _ in range(g):
            counts = [
                (35 - negative) * a + negative * b
                for a, b in zip([*counts, 0], [0, *counts], strict=True)
            ]
        return counts

    # Conditional on the shared cause the intact channel gives 0/35
    # or 20/35 negative signs. Independent replacement gives 6/35 or 14/35.
    unit = 35**g
    a = [10 * (x + y) for x, y in zip(independent(0), independent(20), strict=True)]
    b = [10 * (x + y) for x, y in zip(independent(6), independent(14), strict=True)]
    d = [2 * x // 5 for x in a]
    d[0] += 12 * unit * 5 // 7
    d[g] += 12 * unit * 2 // 7
    e = [(x + y) // 2 for x, y in zip(b, d, strict=True)]
    worlds = [a, b, d, e]
    if any(sum(row) != 20 * unit for row in worlds):
        raise ValueError("Lost group probability")
    return worlds, 20 * unit


def histograms(g, counts):
    groups = 64 // g
    rows = comb(groups + g, g)
    if (
        counts.shape != (rows, 65)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or (counts > groups).any()
        or counts[:, g + 1 :].any()
        or not (counts.sum(1) == groups).all()
        or len(np.unique(counts[:, : g + 1], axis=0)) != rows
    ):
        raise ValueError("Incomplete or duplicate group histogram")
    cells, den = group(g)
    total = den**groups
    mass = np.empty((rows, 4))
    post = np.empty((rows, 2))
    sums = [0] * 4
    for i, hist in enumerate(counts[:, : g + 1].tolist()):
        left = groups
        weights = [1] * 4
        for j, n in enumerate(hist):
            if not n:
                continue
            ways = comb(left, n)
            left -= n
            for w in range(4):
                weights[w] *= ways * cells[w][j] ** n
        for w, n in enumerate(weights):
            sums[w] += n
            mass[i, w] = n / total
        a, b, d, _ = weights
        post[i] = [b / (a + b), (b + d) / (2 * a + b + d)]
    if sums != [total] * 4:
        raise ValueError("Lost histogram probability")
    return mass, post


def vote(x):
    return (x > 1e-12).astype(np.int8) - (x < -1e-12).astype(np.int8)


def brute(pairs, post, mass):
    """Direct vote at each histogram without a sorted threshold lookup."""
    lo, hi = pairs.T
    delta = hi - lo
    out = np.broadcast_to(vote(lo), (2, 4, len(lo))).astype(float)
    # Only affine scores whose votes differ at the endpoints need enumeration.
    changing = np.flatnonzero(vote(lo) != vote(lo + delta))
    for start in range(0, len(changing), 64):
        block = changing[start : start + 64]
        for rule in (0, 1):
            score = lo[block] + post[:, rule, None] * delta[block]
            out[rule][:, block] = mass.T @ vote(score)
    return out


def evaluate(size, counts, ends, mu, side):
    if (
        size.shape != (ROWS,)
        or not np.isin(size, SIZES).all()
        or counts.shape != (ROWS, 65)
        or ends.shape != (2, 6, 2, 1024)
        or not np.isfinite(ends).all()
        or side.shape != (64,)
        or not np.isin(side, [0, 1]).all()
        or mu.shape != (3, 2, 2)
        or not np.isfinite(mu).all()
    ):
        raise ValueError("Invalid group, endpoint or target panel")
    pairs, inverse = np.unique(
        ends.transpose(0, 1, 3, 2).reshape(-1, 2), axis=0, return_inverse=True
    )
    # Restore each row's true requested role using the display and d.
    # The first displayed tool is strong exactly when its sign equals u.
    ticket, order, d, u, z = np.unravel_index(np.arange(1024), (64, 2, 2, 2, 2))
    weak = ((order == side[ticket]) != (d == u)).astype(int)
    target = mu[[0, 1, 1, 1]][:, z, weak] * (2 * u - 1)
    mass = np.empty((ROWS, 4))
    post = np.empty((ROWS, 2))
    select = np.empty((7, 2, 4))
    rate = np.empty((2, 6, 7, 2, 4, 64))
    for i, g in enumerate(SIZES):
        mask = size == g
        prob, p = histograms(g, counts[mask])
        mass[mask], post[mask] = prob, p
        select[i] = (0.5 + 0.5 * vote(p - 0.5)).T @ prob
        actions = brute(pairs, p, prob)[:, :, inverse.ravel()].reshape(2, 4, 2, 6, 1024)
        hit = 0.5 + 0.5 * actions * target[None, :, None, None, :]
        grouped = hit.reshape(2, 4, 2, 6, 64, 8, 2).mean(-2)
        rate[:, :, i] = (grouped @ np.array([2 / 7, 5 / 7])).transpose(2, 3, 0, 1, 4)
    return mass, post, select, rate


def verify(data, mu, policy, score):
    side, _ = tickets.requested(data)
    mass, post, select, rate = evaluate(
        policy["size"], policy["counts"], policy["ends"], mu, side
    )

    def error(source, key, recomputed):
        saved = source[key]
        if saved.shape != recomputed.shape or not np.isfinite(saved).all():
            raise ValueError(f"Incomplete {key} panel")
        return abs(saved - recomputed)

    hist = error(policy, "mass", mass)
    posterior = error(policy, "post", post)
    selection = error(score, "selectWeak", select)
    rates = error(score, "rate", rate)
    worst = max(x.max() for x in (hist, posterior, selection, rates))
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Group probability or decision mismatch")
    return {
        "massError": hist.max(0),
        "postError": posterior.max(0),
        "selectError": selection,
        "rateError": rates.max(-1),
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "histograms": np.asarray(len(mass)),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(data_src.DEST, PINS[6948])
    mu = io.load(law.DEST, PINS[6960])["mu"]
    policy = io.load(src.DEST, PINS[6964])
    score = io.load(src.file(6965, "score"), PINS[6965])
    return {
        "run": 6966,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6948, 6960, 6964, 6965)],
        "layout": "Exact integer group recurrences and histogram probabilities, then direct affine votes at every relevant posterior. Checked counts expected ticket rates.",
    }, verify(data, mu, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
