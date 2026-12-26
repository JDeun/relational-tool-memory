"""R1035. Causal filtering with explicit age and a retained, independent old rule."""

from math import comb

import numpy as np

MODES = ("legacy", "onset", "duration", "both")


def hazard(p):
    # p[i] is the probability of first transition after i+1 observations.
    return p / (1 - np.r_[0.0, p[:-1].cumsum()])


def baseline(n):
    start = 0.25 * (31 / 32) ** np.arange(n) / 32
    end = np.array([comb(k, 3) * 0.25**4 * 0.75 ** (k - 3) for k in range(n)])
    return start, end


def smooth(events, n):
    out = np.zeros(n)
    for delta, mass in ((-1, 0.25), (0, 0.5), (1, 0.25)):
        np.add.at(out, (np.asarray(events) + delta).clip(1, n) - 1, mass / len(events))
    return out


def schedule(start, length, stable, n=64):
    assert len(start) == len(length) > 0 and stable >= 0
    onset = (len(start) + 1) / (len(start) + stable + 2)
    a, b = baseline(n)
    c = 0.2 * a + 0.8 * onset * smooth(start, n)
    d = 0.2 * b + 0.8 * smooth(length, n)
    h = np.array([(hazard(x), hazard(y)) for x, y in ((a, b), (c, b), (a, d), (c, d))])
    assert np.all((h >= 0) & (h <= 1))
    return h


def decode(row, confirmed, error):
    observed, base, point, reported = row
    same = 1.0
    if confirmed is not None:
        assert confirmed in (0, 1) and reported in (0, 1)
        same = 1 - error if reported == confirmed else error
        bit = (np.arange(base.shape[-1]) >> point) & 1
        base = base * np.where(bit == confirmed, 1 - error, error)

    def marginal(table):
        return table.reshape(len(table), -1, 2).sum(1)

    return marginal(observed), marginal(base), same


def filter_age(first, prior, rows, ledger, error, h, *, evidence_out=None):
    """One temporary rule per start time. Branch-specific mass stays on the old rule."""
    n, k = len(rows), len(first)
    modes = len(h)
    assert h.shape[1] == 2 and h.shape[2] >= n
    before = np.broadcast_to(first, (modes, k)).copy()
    recovered = np.zeros_like(before)
    # The same temporary-rule posterior serves both causes. In the fault
    # branch confirmation conditions only the retained rule.
    temp = np.zeros((n, k))
    change = np.zeros((modes, n, k))
    fault = np.zeros_like(change)
    result = np.empty((modes, n, 4, 2))
    for t, row in enumerate(rows):
        obs, base, same = decode(row, ledger.get(t), error)
        pred = temp @ obs
        evidence = pred.sum(-1)
        joint = result[:, t]
        joint[:, 0] = same * (before @ obs)
        joint[:, 1] = same * (change.sum(-1) @ pred)
        joint[:, 2] = (fault * evidence[None, :, None]).sum(1) @ base
        joint[:, 3] = same * (recovered @ obs)
        normalizer = joint.sum((1, 2))
        assert np.all(normalizer > 0)
        if evidence_out is not None:
            evidence_out[:, t] = normalizer
        joint /= normalizer[:, None, None]
        prob = obs.sum(-1)
        before *= same * prob / normalizer[:, None]
        recovered *= same * prob / normalizer[:, None]
        change *= same * evidence[None, :, None] / normalizer[:, None, None]
        fault *= evidence[None, :, None] * base.sum(1) / normalizer[:, None, None]
        temp *= prob
        np.divide(temp, evidence[:, None], out=temp, where=evidence[:, None] > 0)
        exit_rate = h[:, 1, :n, None]
        recovered += ((change + fault) * exit_rate).sum(1)
        for active in (change, fault):
            active[:, 1:] = active[:, :-1] * (1 - exit_rate[:, :-1])
            active[:, 0] = 0.5 * h[:, 0, t, None] * before
        temp[1:] = temp[:-1].copy()
        temp[0] = prior
        before *= 1 - h[:, 0, t, None]
        mass = (before + recovered).sum(1) + (change + fault).sum((1, 2))
        assert np.max(np.abs(mass - 1)) < 1e-10
    return result
