"""Independently replay R8965 queries and integrate latent changes and errors."""

from itertools import product
from math import comb

import numpy as np
import rtm_repair_memodaymigration_sql as sql

eq = np.testing.assert_array_equal


def _array(row, key, shape, kind, limit):
    x = row[key]
    if (
        x.shape != shape
        or x.dtype.kind not in kind
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > limit).any()
    ):
        raise ValueError(f"Invalid {key} trace")
    return x


def _replay(obs, actions, observed):
    """Replay only selected attempts, with independent counters for each arm."""
    for regime in range(3):
        for w, seed in enumerate(obs["seeds"]):
            with sql.Service(seed, regime) as db:
                history, changed = db.history()
                eq(history, obs["history"][w])
                eq(changed, obs["changed"][w])
                replay = np.empty_like(observed[regime, w])
                for arm, blocks in enumerate(actions[regime, w].tolist()):
                    for g, picks in enumerate(blocks):
                        counts = [0] * 8
                        for j, pick in enumerate(picks):
                            replay[arm, g, j] = db.query(
                                8 * g + pick, counts[pick], obs["corrupt"][w, g, j]
                            )
                            counts[pick] += 1
                eq(replay, observed[regime, w], err_msg=f"Regime {regime}, world {w}")


def _posterior(history_b, changed, actions, replies):
    """Integrate two group directions and eight possible corruption patterns.

    Given a group direction, current source bits are independent. A hypothesized
    clean reply pins the corresponding marginal to zero or one. Another probe
    of that address then contributes unit mass or rules the pattern out.
    """
    old = np.array([1 / 17, 0.5, 16 / 17])[history_b.sum(-1)]
    shape = (*actions.shape[:-1], 8)
    actions = actions.reshape(-1, 3)
    replies = replies.reshape(-1, 3)
    rows = np.arange(len(actions))
    total = np.zeros(len(rows))
    weighted = np.zeros((len(rows), 8))
    for switch in (0.2, 0.8):
        # Arms 1 through 4 share the latent group bit. For arms 5 and 6 the
        # probability of a switch is independent of the group direction.
        rate = np.array([switch] * 4 + [0.5] * 2)[:, None, None]
        q = changed[:, None] * rate
        prior = old[:, None] * (1 - q) + (1 - old[:, None]) * q
        prior = np.broadcast_to(prior, shape).reshape(-1, 8)
        for errors in product((False, True), repeat=3):
            pattern = comb(21, 6 - sum(errors)) / comb(24, 6)
            mass = np.full(len(rows), 0.5 * pattern)
            conditional = prior.copy()
            for j in range(3):
                pick = actions[:, j]
                clean_b = replies[:, j] ^ errors[j]
                prob_b = conditional[rows, pick]
                mass *= np.where(clean_b, prob_b, 1 - prob_b)
                conditional[rows, pick] = clean_b
            weighted += mass[:, None] * conditional
            total += mass
    if (total <= 0).any():
        raise ValueError("Impossible probe trace")
    return (weighted / total[:, None]).reshape(shape)


def check(obs, lock):
    """Raise on any mismatch and return counts of audited probabilities and probes."""
    n = len(obs["seeds"])
    if not n:
        raise ValueError("Empty migration panel")
    _array(obs, "seeds", (n,), "iu", 2**31 - 1)
    noise = _array(obs, "corrupt", (n, 8, 3), "b", 1)
    eq(noise.sum((1, 2)), 6)
    old = _array(obs, "history", (n, 64, 2, 3), "iu", 7)
    changed = _array(obs, "changed", (n, 64), "biu", 1).reshape(n, 8, 8)
    order = _array(obs, "order", (n, 8, 8), "iu", 7)
    eq(np.sort(order, axis=-1), np.broadcast_to(np.arange(8), order.shape))
    shape = (3, n, 7, 8, 3)
    actions = _array(lock, "actions", shape, "iu", 7)
    observed = _array(lock, "observed", (*shape, 3), "iu", 7)
    prob = _array(lock, "prob", (3, n, 7, 64), "f", 1)
    pred = _array(lock, "pred", prob.shape, "biu", 1)
    eq(actions[:, :, 0], actions[:, :, 1])
    eq(actions[:, :, 3], actions[:, :, 6])
    distinct = (np.diff(np.sort(actions, axis=-1), axis=-1) != 0).all(axis=-1)
    eq(distinct[:, :, 2], True)
    eq(distinct[:, :, 4], False)
    _replay(obs, actions, observed)

    history_b = (old[..., 1] == old[..., 2]).reshape(n, 8, 8, 2)
    replies = observed[..., 1] == observed[..., 2]
    uncertainty = (changed == 1) | (history_b[..., 0] != history_b[..., 1])
    for w, g in np.ndindex(n, 8):
        ranked = sorted(order[w, g], key=lambda i: not uncertainty[w, g, i])
        eq(actions[:, w, 0, g], np.tile(ranked[:3], (3, 1)))
    if "trees" in lock:
        trees = _array(lock, "trees", (n, 7, 8, 7), "iu", 7)
        first, second = replies[..., 0], replies[..., 1]
        path = np.stack(
            (np.zeros_like(first), 1 + first, 3 + 2 * first + second), axis=-1
        )
        eq(actions, np.take_along_axis(trees[None], path, axis=-1))
    expected = np.empty((3, n, 7, 8, 8))
    legacy = expected[:, :, 0]
    legacy[:] = history_b[..., 0]
    for j in range(3):
        np.put_along_axis(
            legacy,
            actions[:, :, 0, :, j : j + 1],
            replies[:, :, 0, :, j : j + 1],
            axis=-1,
        )
    expected[:, :, 1:] = _posterior(
        history_b, changed, actions[:, :, 1:], replies[:, :, 1:]
    )
    expected = expected.reshape(prob.shape)
    np.testing.assert_allclose(prob, expected, rtol=0, atol=1e-12)
    eq(pred, expected > 0.5 + 1e-12)
    eq(pred, prob > 0.5 + 1e-12)
    return np.array([prob.size, actions.size], dtype=np.int64)
