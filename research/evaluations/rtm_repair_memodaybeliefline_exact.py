"""Check the three equally likely change mechanisms from probe transcripts.

Once a prefix fixes the next batch, matching all eight replies is necessary
and sufficient to reproduce the path. No extra probability factor for the
chosen ranks belongs in a likelihood. Only the order-randomized mechanism
uses exchangeability of unqueried sites.
"""

from fractions import Fraction
from math import comb

import numpy as np


def _enumerate(states, mask, positive):
    """Count each generating state, including duplicates after a single flip."""
    match = (mask[:, None] & states) == positive[:, None]
    if not np.all(match.sum(axis=0) == 1):
        raise ValueError("Each possible state must reach exactly one transcript")
    paths = match.argmax(axis=0)
    changed = (states[:, None] >> np.arange(32)) & 1
    joint = np.zeros((256, 32), dtype=np.int64)
    np.add.at(joint, paths, changed)
    return match.sum(axis=1) / states.size, joint / states.size


def _permuted():
    """Return path mass and joint mass of that path and one more positive bit.

    Conditional on k changes, all C(32,k) subsets are equally likely. Fixing
    the observed positives leaves 24 free sites, or 23 after specifying an
    additional unobserved site as positive. The two constant patterns each
    occur once. Every intermediate k arises from two boundary patterns.
    """
    table = []
    for r in range(9):
        row = []
        for extra in (0, 1):
            total = Fraction()
            for k in range(r + extra, r + 25):
                multiplicity = 1 if k in (0, 32) else 2
                total += Fraction(
                    multiplicity * comb(24 - extra, k - r - extra),
                    64 * comb(32, k),
                )
            row.append(float(total))
        table.append(row)
    return np.array(table)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11, equal_nan=False)


def verify(ranks, bits, likelihood, posterior):
    """Audit all 256 transcripts, in any row order, for a 3+3+2 schedule."""
    ranks, bits = np.asarray(ranks), np.asarray(bits)
    for x in (ranks, bits):
        if x.shape != (256, 8) or x.dtype.kind not in "iu":
            raise ValueError("Expected 256 eight-probe integer paths")
    ranks = ranks.astype(np.int64)
    bits = bits.astype(np.int64)
    if not np.isin(bits, (0, 1)).all() or np.any((ranks < 0) | (ranks >= 32)):
        raise ValueError("Invalid rank or response")
    if np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0):
        raise ValueError("A path revisited a rank")
    codes = bits @ (1 << np.arange(7, -1, -1))
    if np.unique(codes).size != 256:
        raise ValueError("Incomplete set of binary transcripts")
    ordered = ranks[codes.argsort()]
    for start, stop in ((0, 3), (3, 6), (6, 8)):
        groups = ordered[:, start:stop].reshape(1 << start, -1, stop - start)
        if not np.all(groups == groups[:, :1]):
            raise ValueError("Dispatch depends on a reply not yet observed")

    likelihood, posterior = np.asarray(likelihood), np.asarray(posterior)
    for x, columns in ((likelihood, 3), (posterior, 32)):
        if (
            x.shape != (256, columns)
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
            or np.any((x < -1e-11) | (x > 1 + 1e-11))
        ):
            raise ValueError("Invalid probabilities")

    switches = np.array(
        [
            ((1 << t) - 1) ^ initial
            for initial in (0, (1 << 32) - 1)
            for t in range(1, 33)
        ],
        dtype=np.int64,
    )
    exceptions = (switches[:, None] ^ (1 << np.arange(32))).ravel()
    probes = 1 << ranks
    mask = probes.sum(axis=1)
    positive = (probes * bits).sum(axis=1)
    p0, j0 = _enumerate(switches, mask, positive)
    p1, j1 = _enumerate(exceptions, mask, positive)
    p2, extra = _permuted()[bits.sum(axis=1)].T
    j2 = np.tile(extra[:, None], (1, 32))
    np.put_along_axis(j2, ranks, p2[:, None] * bits, axis=1)

    _close(likelihood, np.column_stack((p0, p1, p2)))
    _close(likelihood.sum(axis=0), np.ones(3))
    # Equal priors cancel. Permutations give every transcript positive mass.
    _close(posterior, (j0 + j1 + j2) / (p0 + p1 + p2)[:, None])
    _close(np.take_along_axis(posterior, ranks, axis=1), bits)
    # Complement symmetry makes the unconditional marginal 1/2 at every rank.
    _close(likelihood.mean(axis=1) @ posterior, np.full(32, 0.5))
