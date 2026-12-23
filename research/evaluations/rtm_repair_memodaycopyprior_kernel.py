"""Infer each address's flip risk given observed duplicate behavior."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=33)
def history_weight(d):
    """Probability of high copy rate after 32 old randomized duplicate reads."""
    if not 0 <= d <= 32:
        raise ValueError("Invalid disagreement count")
    low = 1897**d * (8192 - 1897) ** (32 - d)
    high = 271**d * (8192 - 271) ** (32 - d)
    return high / (low + high)


def classify(old, site, copy, reply):
    # 0 unseen, 1 match, 2 conflict, 3 both match, 4 mixed, 5 both conflict.
    group = [0] * 32
    for a, c, r in zip(site, copy, reply, strict=True):
        a = int(a)
        if (
            a < 0
            or a >= 32
            or c not in (0, 1)
            or (not c and group[a])
            or (c and group[a] not in (1, 2))
        ):
            raise ValueError("Repeated or invalid cache read")
        bit = int(old[a] != r)
        group[a] = 2 + group[a] + bit if c else 1 + bit
    return np.asarray(group)


@lru_cache(maxsize=8)
def masses(rho):
    """Joint masses for unchanged/changed and each evidence class."""
    regimes = []
    for q, e in ((1 / 32, 3 / 8), (3 / 8, 1 / 32)):
        prior = np.array([1 - q, q])
        agree = np.array([1 - e, e])
        disagree = 1 - agree
        regimes.append(
            prior
            * np.stack(
                [
                    np.ones(2),
                    agree,
                    disagree,
                    agree * (rho + (1 - rho) * agree),
                    agree * disagree * (1 - rho),
                    disagree * (rho + (1 - rho) * disagree),
                ]
            )
        )
    return np.stack(regimes)


@lru_cache(maxsize=2048)
def components(counts, rho):
    joint = masses(rho)
    evidence = joint.sum(-1)
    # Under perfect copying, discordance is unreachable.
    if rho == 1 and counts[4]:
        raise ValueError("Inconsistent shared errors")
    likelihood = np.prod(evidence ** np.array(counts), axis=1)
    conditional = np.divide(
        joint[..., 1], evidence, out=np.zeros_like(evidence), where=evidence != 0
    )
    return likelihood @ conditional, likelihood.sum()


@lru_cache(maxsize=8192)
def risks(counts, d):
    a, b = components(counts, 0)
    lo, lz = components(counts, 1 / 8)
    hi, hz = components(counts, 7 / 8)
    full = history_weight(d)

    def marginal(t):
        return ((1 - t) * lo + t * hi) / ((1 - t) * lz + t * hz)

    return np.stack([a / b, marginal(0.5), marginal(full), marginal(0.25 + 0.5 * full)])


def estimate(history, old, site, copy, reply):
    if history.shape != (32, 2) or old.shape != (32,) or len(site) != 8:
        raise ValueError("Expected 32 old probes, 32 directions and eight reads")
    d = int(np.count_nonzero(history[:, 0] != history[:, 1]))
    group = classify(old, site, copy, reply)
    counts = tuple(np.bincount(group, minlength=6).tolist())
    probabilities = risks(counts, d)
    result = np.empty((5, 32))
    result[[0, 2, 3, 4]] = probabilities[:, group]
    # The first-only reader never uses a repeated result, even on a conflict.
    first = site[copy == 0]
    result[1] = 13 / 64
    result[1, first] = np.where(old[first] == reply[copy == 0], 3 / 158, 0.5)
    result[np.abs(result - 0.5) < 1e-14] = 0.5
    return result
