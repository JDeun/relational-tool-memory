"""Independent request priorities and branch reconstruction for R8221."""

import numpy as np
from rtm_repair_memodispute_replay import replay as beliefs
from rtm_repair_memofollow_verify import direct_scores, signed

_TOL = 1e-12


def _rank(peak, probe):
    if (
        peak.shape != (256, 4, 2)
        or peak.dtype.kind != "f"
        or not np.isfinite(peak).all()
    ):
        raise ValueError("Expected eight finite rule strengths per sentence")
    if probe.shape != (256, 4) or not np.isin(probe, (-1, 1)).all():
        raise ValueError("Expected signed probe features")
    rank = np.empty((128, 3), np.float64)
    for i in range(128):
        row = peak[128 + i].astype(np.float64)
        weight = np.exp(32 * (row - row.max()))
        weight /= weight.sum()
        # The first entry on each axis is the negative rule, the second positive.
        positive = (probe[128 + i] == 1).astype(int)
        yes = weight[np.arange(4), positive]
        no = weight[np.arange(4), 1 - positive]
        first, second = sorted(weight.flat, reverse=True)[:2]
        rank[i] = min(yes.max(), no.max()), min(yes.sum(), no.sum()), second - first
    return rank


def _unobserved(d, emb):
    initial = beliefs(emb, d["bits"], d["train"])
    features = signed(d["bits"])[128:]
    # The first returned margin is a caller-supplied coefficient prediction.
    # Keep only the eleven independent nearest-neighbor and kernel fits.
    raw = direct_scores(d, emb, np.zeros((256, 4)))[..., 1:]
    out = np.empty((128, 8, 24), bool)
    for i, basis in enumerate(features):
        out[i, :, 0] = basis @ initial["coeff"][i, 0] > _TOL
        out[i, :, 1] = basis @ initial["nearest"][i] > _TOL
        # Unlike the captured peak layout, direct tie-breaking is positive first.
        rules = np.stack([s * axis for axis in basis.T for s in (1, -1)])
        for k, margin in enumerate(raw[i].T):
            scores = (rules * margin).mean(axis=1)
            difference = scores - scores.max()
            winner = np.flatnonzero(difference >= -_TOL)[0]
            weights = np.exp(8 * difference)
            out[i, :, 2 + k * 2] = rules[winner] > 0
            out[i, :, 3 + k * 2] = weights @ rules / weights.sum() > _TOL
    return out


def replay(d, x, h, j):
    """Return request ranks and actions for skip, reported zero and reported one."""
    actions = h["actions"]
    if j not in (0, 1) or actions.shape != (2, 128, 2, 8, 33):
        raise ValueError("Invalid backbone or action layout")
    visible = actions[j]
    if not np.isin(visible, (0, 1)).all():
        raise ValueError("Expected binary actions")
    for k, name in ((7, "noCheck"), (8, "off")):
        np.testing.assert_array_equal(
            visible[:, 0, :, k], visible[:, 1, :, k], err_msg=name
        )
    rank = _rank(x["peak"], x["probe"])
    table = np.empty((128, 3, 8, 26), bool)
    table[:, 0, :, :2] = visible[:, 0, :, 7:9]
    table[:, 0, :, 2:] = _unobserved(d, x["emb"])
    table[:, 1:, :, 0] = visible[..., 0]
    table[:, 1:, :, 1:] = visible[..., 8:]
    return {"rank": rank, "table": table}
