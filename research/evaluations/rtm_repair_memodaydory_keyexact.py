"""Exact eight-read expectations for a frozen, response-adaptive key policy."""

from fractions import Fraction
from math import prod

import numpy as np

_HALF = Fraction(1, 2)
_UNIT = 32**3 * 8


def _preference():
    from rtm_repair_memodaydory_keyplan import preference

    return preference()


def _leaves(plan):
    """Recover ordered probe paths, retaining the key used on each second read."""
    action, key, flip = (plan[k] for k in ("action", "key", "flip"))
    if (
        action.shape != (256,)
        or action.dtype != np.int8
        or key.shape != (3, 256)
        or key.dtype != np.int8
        or flip.shape != (256, 6)
        or flip.dtype != np.bool_
    ):
        raise ValueError("Invalid key decision tree")
    leaves = []
    for leaf in range(256, 512):
        node = 1
        sizes = [32, 0, 0]
        pairs = []
        for shift in range(7, -1, -1):
            bit = (leaf >> shift) & 1
            group = int(action[node])
            if group not in (0, 1, 2) or not sizes[group]:
                raise ValueError("Probe unavailable for this reply prefix")
            choices = tuple(key[:, node].tolist())
            sizes[group] -= 1
            if group == 0:
                if choices != (-1, -1, -1):
                    raise ValueError("Key used before first cache read")
                sizes[1 + bit] += 1
            else:
                if choices[0] != 0 or any(c not in (0, 1) for c in choices):
                    raise ValueError("Invalid revalidation key")
                # Equal numbers of disagreements have equal ordered mass.
                # The 01 and 10 branches are each counted once, never doubled.
                pairs.append((2 + group + bit, choices))
            node = 2 * node + bit
        leaves.append((tuple(sizes), pairs, flip[node - 256].tolist()))
    return leaves


def _rows(q, e, copy):
    """One site's (keep, change) masses. The copy numerator is in eighths."""
    rows = []
    for bits in ((), (0,), (1,), (0, 0), (0, 1), (1, 1)):
        weights = []
        for changed, prior in enumerate((32 - q, q)):
            rate = [e if bit != changed else 32 - e for bit in bits]
            if not bits:
                likelihood = 8 * 32**2
            elif len(bits) == 1:
                likelihood = 8 * 32 * rate[0]
            else:
                likelihood = (8 - copy) * prod(rate)
                if bits[0] == bits[1]:
                    likelihood += copy * 32 * rate[0]
            weights.append(prior * likelihood)
        rows.append((sum(weights), weights))
    return rows


def _conditional(leaves, ordinary, refreshed, mode, effective):
    """Fix the effective key for the entire history before summing transcripts."""
    mass = reward = 0
    for sizes, pairs, flip in leaves:
        terms = [(n, j, ordinary[j]) for j, n in enumerate(sizes) if n]
        for j, keys in pairs:
            rows = refreshed if keys[mode] == effective else ordinary
            terms.append((1, j, rows[j]))
        joint = prod(total**n for n, _, (total, _) in terms)
        if not joint:
            continue
        mass += joint
        # Replace the marginal of one site by its mass for the chosen sign.
        reward += sum(
            n * (joint // total) * weights[flip[j]] for n, j, (total, weights) in terms
        )
    if mass != _UNIT**32:
        raise ArithmeticError("Reply paths do not partition the world")
    return Fraction(reward, mass)


def expected(plan):
    """Return exact-comparison gates and JSON-friendly hits per 32 sites."""
    leaves = _leaves(plan)
    pref = _preference()
    if not isinstance(pref, Fraction) or not 0 <= pref <= 1:
        raise ValueError("Expected an exact probability of prior preference")
    hits = np.empty((4, 3, 2, 6), dtype=object)
    for copy, numerator in enumerate((0, 4, 8)):
        for twin, (q, e) in enumerate(((1, 12), (12, 1))):
            ordinary = _rows(q, e, numerator)
            # A successful 3/4 refresh replaces a copy with an independent draw.
            refreshed = _rows(q, e, numerator // 4)
            plain = _conditional(leaves, ordinary, refreshed, 0, None)
            by_mode = [
                tuple(_conditional(leaves, ordinary, refreshed, m, k) for k in (0, 1))
                for m in range(3)
            ]
            hits[3, copy, twin, :] = plain
            for link, start in enumerate((pref, _HALF, 1 - pref)):
                # A derangement takes the preferred key from another independent
                # history. It has the random key's marginal, even under reversal.
                hits[link, copy, twin, 0] = plain
                for arm, (mode, p) in enumerate(
                    ((0, _HALF), (0, start), (0, _HALF), (1, _HALF), (2, start)), 1
                ):
                    same, opposite = by_mode[mode]
                    hits[link, copy, twin, arm] = p * same + (1 - p) * opposite
    if (hits[:, 0] != hits[:, 0, :, :1]).any():
        raise ArithmeticError("Key effect with no copying")

    # Compare fractions before conversion. The first two gates are strict.
    gaps = [
        sum((hits[link, :, :, 5] - hits[link, :, :, control]).flat) / 6
        for link, control in ((0, 1), (2, 2), (1, 1))
    ]
    passes = [gaps[0] > 0, gaps[1] > 0, gaps[2] >= 0]
    return {
        "hits": hits.astype(float).tolist(),
        "passes": passes,
        "primary": all(passes),
        "preference": float(pref),
        "exactGaps": list(map(str, gaps)),
    }
