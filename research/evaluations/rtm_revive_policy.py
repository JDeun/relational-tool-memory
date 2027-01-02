"""Joint two-endpoint Bayes decisions for four alternative single inspections.

Only the 52 explicit outcomes from copying and shared masks are enumerated.
The independent component is included analytically, even for observations
absent from every stored frame. All ties use the smallest ID after rounding.
"""

import numpy as np

_BLOCK = 256


def _support(h, p):
    n = len(h)
    masks = np.arange(16, dtype=np.int32)[None, None, :, None]
    recent = h[:, 3:4, None, :]
    older = h[:, 2::-1, None, :]
    mixed = (older & masks) | (recent & (15 ^ masks))
    outcomes = np.concatenate([h[:, ::-1], mixed.reshape(n, 48, 4)], axis=1)
    weights = np.concatenate([p[:, :4], np.repeat(p[:, 4:7] / 16, 16, axis=1)], axis=1)
    return outcomes, weights.ravel()


def _group(keys, weights):
    # Sorted keys encode a decision context and a pair. Combine aliases
    # BEFORE selecting the winning pair, including repeated shared masks.
    keys = keys.ravel()
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    start = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    dense = sorted_keys[start]
    return dense // 256, dense % 256, np.add.reduceat(weights[order], start)


def _best(rows, pair, mass, baseline, default):
    # The fresh mass is constant over compatible pairs within each context.
    # A default is necessary for ties with compatible but unlisted pairs.
    best = baseline.copy()
    np.maximum.at(best, rows, mass)
    top = np.round(best, 12)
    winner = np.where(
        top == 0, 0, np.where(np.round(baseline, 12) == top, default, 256)
    )
    tied = np.round(mass, 12) == top[rows]
    np.minimum.at(winner, rows[tied], pair[tied])
    return best, winner


def _block(h, p):
    n = len(h)
    outcomes, weights = _support(h, p)
    pair_ids = 16 * outcomes[:, :, 0] + outcomes[:, :, 1]
    batch = np.arange(n, dtype=np.int32)[:, None]
    sample, pairs, extra = _group(batch * 256 + pair_ids, weights)
    fresh = p[:, 7] / 256
    marginal = extra + fresh[sample]
    _, blind = _best(sample, pairs, marginal, fresh, 0)
    utilities = np.empty((n, 4), dtype=np.float64)
    decoding = np.empty((n, 4, 16), dtype=np.int64)
    obs = np.arange(16, dtype=np.int32)
    diag = np.repeat(fresh, 16)
    uniform = diag / 16
    for a in range(4):
        if a < 2:
            # The inspection reveals one coordinate of the pair. Thus only
            # compatible pairs receive probability and the blind mass applies.
            row = 16 * sample + (pairs // 16 if a == 0 else pairs % 16)
            default = np.tile(16 * obs if a == 0 else obs, n)
            best, winner = _best(row, pairs, marginal, diag, default)
        else:
            keys = (16 * batch + outcomes[:, :, a]) * 256 + pair_ids
            row, target, addition = _group(keys, weights)
            best, winner = _best(row, target, addition + uniform[row], uniform, 0)
        utilities[:, a] = best.reshape(n, 16).sum(axis=1)
        decoding[:, a] = winner.reshape(n, 16)
    return utilities, decoding, blind


def plan(h, p):
    """Return utility, inspection, conditional pair lookup and blind pair.

    h contains the last four full frames (oldest first). p is the smoothed
    prior over four copies, three shared-mask mixtures and fresh outcomes.
    This routine does not receive any next-frame information.
    """
    h = np.asarray(h)
    p = np.asarray(p, dtype=np.float64)
    if (
        h.ndim != 3
        or h.shape[1:] != (4, 4)
        or not np.issubdtype(h.dtype, np.integer)
        or (h < 0).any()
        or (h > 15).any()
    ):
        raise ValueError("invalid four-frame history")
    if (
        p.shape != (len(h), 8)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p[:, 7] <= 0).any()
        or not np.allclose(p.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    ):
        raise ValueError("invalid smoothed mixture prior")
    n = len(h)
    utilities = np.empty((n, 4), dtype=np.float64)
    decoding = np.empty((n, 4, 16), dtype=np.int64)
    blind = np.empty(n, dtype=np.int64)
    for start in range(0, n, _BLOCK):
        s = slice(start, start + _BLOCK)
        utilities[s], decoding[s], blind[s] = _block(h[s].astype(np.int32), p[s])
    choice = np.round(utilities, 12).argmax(axis=1)
    return utilities, choice, decoding, blind
