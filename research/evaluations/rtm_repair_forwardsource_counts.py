"""R7380. Independent source decisions from seven peer agreement bits."""

from itertools import product
from math import prod

import numpy as np

# Reliability of a consensus and of the first inspection in twentieths.
_WORLDS = ((19, 13), (13, 19))


def _first():
    """Joint law of latent rule, displayed history code, and returned rule."""
    joint = np.zeros((2, 2, 4, 2), int)
    for env, (p, q) in enumerate(_WORLDS):
        # Consensus and split masses are 60/80 and 20/80 respectively.
        receipt = (3 * p, 3 * (20 - p), 10, 10)
        for world, h, observed in np.ndindex(2, 4, 2):
            joint[env, world, h, observed] = receipt[h ^ world] * (
                q if observed == world else 20 - q
            )
    # Marginalize the unobserved world before comparing all eight outcomes.
    if not np.array_equal(joint[0].sum(0), joint[1].sum(0)):
        raise ValueError("First-observation distributions differ")
    return joint / 3200


def _source():
    """Integrate the 128 strings of agreement bits without fitting the copy rate."""
    match = [q * q + (20 - q) ** 2 for _, q in _WORLDS]
    totals = [[0, 0] for _ in range(3)]
    for pattern in product((0, 1), repeat=7):
        likelihood = [prod(a if bit else 400 - a for bit in pattern) for a in match]
        # The policy always assumes two independently generated probes.
        prefer_probe = (
            1 + (likelihood[1] > likelihood[0]) - (likelihood[0] > likelihood[1])
        )
        for copy, env in np.ndindex(3, 2):
            # With probability copy/2 the second bit repeats the first.
            same = copy * 400 + (2 - copy) * match[env]
            mass = prod(same if bit else 800 - same for bit in pattern)
            totals[copy][env] += prefer_probe * mass
    return np.array(totals, dtype=float) / (2 * 800**7)


def counts(index, truth, raw):
    """Return expected credits by model, copy rate, environment, tool and policy."""
    index, truth, raw = map(np.asarray, (index, truth, raw))
    if (
        index.ndim != 2
        or index.shape[0] != 128
        or index.shape[1] < 1
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 16))
        or truth.shape != (2, 128)
        or not np.isin(truth, (-1, 1)).all()
        or raw.shape != (2, 4, 2, 128, 252)
        or not np.isin(raw, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid paired-world data")
    joint, source = _first(), _source()
    # The peer decision excludes this operation, hence its probability
    # multiplies the two fixed policies' expected credits independently.
    fixed = np.zeros((2, 2, 128, 5))
    for world, receipt, observed in np.ndindex(2, 4, 2):
        keep = receipt if receipt < 2 else observed
        votes = np.stack(
            (
                raw[:, keep, 0, :, 3],
                raw[:, observed, 0, :, 3],
                raw[:, keep, keep, :, 251],
                raw[:, observed, observed, :, 251],
                raw[:, 0, 0, :, 0],
            ),
            axis=-1,
        )
        credit = np.where(votes == 0, 0.5, votes == truth[world, :, None])
        fixed += credit[:, None] * joint[None, :, world, receipt, observed, None, None]
    groups = np.empty((2, 3, 2, 8, 6))
    for g in range(8):
        keep, probe, direct_keep, direct_probe, off = (
            fixed[:, :, index[:, 0] == g].mean(2).transpose(2, 0, 1)
        )
        for copy, rate in enumerate(source):
            groups[:, copy, :, g] = np.stack(
                (
                    keep,
                    probe,
                    (keep + probe) / 2,
                    keep + rate * (probe - keep),
                    direct_keep + rate * (direct_probe - direct_keep),
                    off,
                ),
                axis=-1,
            )
    return {"groups": groups, "source": source}
