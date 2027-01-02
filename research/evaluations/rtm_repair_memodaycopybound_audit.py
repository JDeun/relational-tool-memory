"""R9468 audit by terminal DP counts and conditioning on four copy coins."""

from collections import Counter
from math import comb

import numpy as np
from rtm_repair_memodaytwincache_exact import best


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)


def _terminal():
    """Count ordered paths reaching each unordered terminal observation state."""
    paths = Counter({(0, 0, 0, 0, 0): 1})
    for _ in range(8):
        following = Counter()
        for state, count in paths.items():
            action = best(state)[1]
            for bit in (0, 1):
                nxt = list(state)
                if action:
                    nxt[action - 1] -= 1
                    nxt[1 + action + bit] += 1
                else:
                    nxt[bit] += 1
                following[tuple(nxt)] += count
        paths = following
    np.testing.assert_equal(sum(paths.values()), 256)
    return paths


def _local(change, error):
    """Joint mass by evidence type, fresh/copied second error and true flip."""
    prior = np.array([1 - change, change])
    agree = np.array([1 - error, error])
    first = (agree, 1 - agree)
    # Mixed pairs have the mass of one ordering. Path counts include both.
    rows = [prior[None, :], *(prior[None, :] * a for a in first)]
    for a, b in ((0, 0), (0, 1), (1, 1)):
        rows.append(prior * np.stack([first[a] * first[b], first[a] * (a == b)]))
    return rows


def _conditional():
    """Joint evidence and true flip for a random site at each copy count k.

    Pad any unused repeat opportunities with unconstrained coins. A sequence
    of four coins is uniform given its number of copies, so convolution and
    division by C(4,k) give degree-four Bernstein coefficients directly.
    """
    rows = []
    regimes = (_local(1 / 32, 12 / 32), _local(12 / 32, 1 / 32))
    for state, multiplicity in _terminal().items():
        sizes = (32 - sum(state), *state)
        padding = 4 - sum(sizes[3:])
        for selected, count in enumerate(sizes):
            if not count:
                continue
            mass = np.zeros((5, 2))
            for local in regimes:
                others = np.ones(1)
                for _ in range(padding):
                    others = np.convolve(others, [1, 1])
                for j in range(1, 6):
                    evidence = local[j].sum(1)
                    for _ in range(sizes[j] - int(selected == j)):
                        others = np.convolve(others, evidence)
                for flip in (0, 1):
                    mass[:, flip] += np.convolve(others, local[selected][:, flip])
            rows.append(mass * (multiplicity * count / (32 * 2)))
    joint = np.stack(rows, axis=1) / np.array([1, 4, 6, 4, 1])[:, None, None]
    _close(joint.sum((1, 2)), np.ones(5))
    _close(joint[:, :, 1].sum(1), np.full(5, 13 / 64))
    return joint


def _binomial(n, probabilities):
    pmf = np.array(
        [
            [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
            for p in probabilities
        ]
    )
    _close(pmf.sum(1), np.ones(len(probabilities)))
    return pmf


def check_theory(result):
    """Check all weights without fitting the registered five-point polynomial."""
    conditional = _conditional()
    basis = _binomial(4, np.arange(9) / 8)
    joint = np.einsum("rk,kst->rst", basis, conditional)
    _close(joint.sum((1, 2)), np.ones(9))

    # Historical trials draw independent regimes. Current observations all
    # share a regime, already marginalized after the site products above.
    disagreement = sum(e * (1 - e) for e in (12 / 32, 1 / 32))
    history = _binomial(32, disagreement * np.array([7 / 8, 1 / 8]))
    marginal = history.mean(0)
    posterior = history[1] / history.sum(0)
    alpha = np.arange(33)[:, None] / 64
    weight = (0.5 + alpha * (posterior - 0.5))[:, :, None, None]
    selected = (1 - weight) * joint[1] + weight * joint[7]
    prediction = selected[..., 1] / selected.sum(-1)
    losses = (prediction[..., None] - np.arange(2)) ** 2
    absolute = np.einsum("adst,rst->adr", losses, joint, optimize=True)
    fixed = np.einsum("adr,d->ar", absolute, marginal)
    excess = fixed - fixed[:1]

    by_count = np.einsum("adst,d,kst->ak", losses, marginal, conditional, optimize=True)
    bernstein = by_count - by_count[:1]
    _close(result["bernstein"], bernstein)
    _close(result["bernstein"] @ basis.T, excess)

    # With probability 3/4 the current rate is the historical one, otherwise
    # it is the other rate. The past low/high hypotheses have equal prior.
    transition = np.array([[3, 1], [1, 3]]) / 8
    expected = np.einsum("adr,hd,hr->a", absolute[:, :, [1, 7]], history, transition)
    _close(result["expected"], expected)
    eligible = bernstein.max(axis=1) <= 0.00075
    chosen = np.argmin(np.where(eligible, expected, np.inf))
    np.testing.assert_array_equal(result["step"], chosen)
