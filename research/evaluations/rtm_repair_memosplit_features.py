"""Signed evidence for each rule, with the training query's family withheld."""

import numpy as np
from rtm_repair_memodispute_replay import _normalize
from rtm_repair_memofollow_direct import _canonical, _unit
from rtm_repair_memofollow_features import basis
from rtm_repair_memofollowblock_features import _validate


def evidence(emb, bits, train, group):
    """Choose one diagnostic from eligible training records, before any reply."""
    emb, bits, train, group = _validate(emb, bits, train, group)
    signed, states = _canonical(bits, train)
    projected = ((2.0 * train - 1)[..., None] * basis(bits)[:128]).mean(axis=1)
    if not (np.abs(projected).max(axis=1) == 1).all():
        raise ValueError("Expected a single signed training rule for each sentence")

    raw = _unit(emb)
    centered = raw - raw[:128].mean(axis=0)
    centered[np.linalg.norm(centered, axis=1) <= 1e-12] = 0
    vectors = _unit(centered)
    sim = vectors @ vectors[:128].T
    sim[:128][group[:, None] == group[None, :]] = -np.inf
    peak = np.empty((256, 4, 2), np.float64)
    for axis in range(4):
        for index, sign in enumerate((-1, 1)):
            eligible = projected[:, axis] == sign
            peak[:, axis, index] = sim[:, eligible].max(axis=1, initial=-np.inf)
    if not np.isfinite(peak).all():
        raise ValueError("All eight signed rules need eligible training examples")

    mass = np.exp(16 * (sim - sim.max(axis=1, keepdims=True)))
    mass /= mass.sum(axis=1, keepdims=True)
    dist = np.abs(mass @ (signed > 0) - 0.5)
    choice = (dist <= dist.min(axis=1, keepdims=True) + 1e-12).argmax(axis=1)
    q, main, partner = 2.0 * ((choice >> np.array([[2], [1], [0]])) & 1) - 1
    return {
        "peak": peak,
        "choice": choice,
        "probe": np.column_stack((q, main, partner, main * partner)),
        "reply": signed[np.arange(128), choice[:128]],
        "states": states,
    }


def replay(emb, bits, train, group):
    """Recover rules by exact truth-table matching and replay each eligible subset."""
    emb, bits, train, group = _validate(emb, bits, train, group)
    main = bits[..., 0] != bits[..., 1]
    partner = bits[..., 2] != bits[..., 3]
    state = 4 * bits[..., 4].astype(np.int64) + 2 * main + partner
    order = state.argsort(axis=1)
    if not np.array_equal(
        np.take_along_axis(state, order, axis=1), np.tile(np.arange(8), (256, 1))
    ):
        raise ValueError("Each sentence must cover eight distinct states")
    y = 2.0 * np.take_along_axis(train, order[:128], axis=1) - 1
    table = np.array(
        [
            [-1, -1, -1, -1, 1, 1, 1, 1],
            [-1, -1, 1, 1, -1, -1, 1, 1],
            [-1, 1, -1, 1, -1, 1, -1, 1],
            [1, -1, -1, 1, 1, -1, -1, 1],
        ],
        np.float64,
    )
    rules = np.stack((-table, table), axis=1).reshape(8, 8)
    match = (y[:, None] == rules).all(axis=-1)
    if not match.any(axis=1).all():
        raise ValueError("Training rule does not match the signed truth tables")
    index = match.argmax(axis=1)

    raw = _normalize(emb)
    raw -= raw[:128].sum(axis=0) / 128
    raw[(raw**2).sum(axis=1) <= 1e-24] = 0
    unit = _normalize(raw)
    cosine = unit @ unit[:128].T
    peak = np.full((256, 8), -np.inf)
    choice = np.empty(256, np.int64)
    for i in range(256):
        pool = np.flatnonzero(group != group[i]) if i < 128 else np.arange(128)
        scores = cosine[i, pool]
        np.maximum.at(peak[i], index[pool], scores)
        if not np.isfinite(peak[i]).all():
            raise ValueError("Missing eligible examples for a signed rule")
        weights = np.exp(16 * scores)
        # Half the absolute signed expectation equals the distance from 50%.
        distance = np.abs(weights @ y[pool]) / (2 * weights.sum())
        choice[i] = np.flatnonzero(distance <= distance.min() + 1e-12)[0]
    return {
        "peak": peak.reshape(256, 4, 2),
        "choice": choice,
        "probe": table[:, choice].T,
        "reply": y[np.arange(128), choice[:128]],
        "states": state[128:],
    }
