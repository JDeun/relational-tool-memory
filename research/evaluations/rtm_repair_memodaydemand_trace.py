"""Audit rank-level information values and the five demand policies for R9165."""

import numpy as np
import rtm_repair_memodayninth_exact as ninth
from rtm_repair_memodaywal_audit import _tables

eq = np.testing.assert_array_equal


def _values(table, plan, values):
    """Recover gain via excess conditional loss of keeping the original action."""
    ninth.verify(table, plan)
    p = table["posterior"]
    for prob in (p, plan["after"]):
        if not np.all((prob >= 0) & (prob <= 1)):
            raise ValueError("Invalid demand posterior")
    gain = values["gain"]
    if gain.shape != (256, 32, 32) or gain.dtype != np.float64:
        raise ValueError("Expected one loss reduction per path, query and target rank")
    if not np.isfinite(gain).all():
        raise ValueError("Nonfinite information value")
    seen = np.zeros((256, 32), dtype=bool)
    np.put_along_axis(seen, table["ranks"], True, axis=1)
    eq(gain[seen], 0)
    path, rank = np.nonzero(~seen)
    old = p[path] > 0.5
    expected = np.zeros_like(p[path])
    # A changed optimal action saves |2q-1| at posterior q. An unchanged
    # action saves zero. Average over the next reply before choosing a site.
    for reply in (0, 1):
        q = plan["after"][path, rank, reply]
        weight = p[path, rank] if reply else 1 - p[path, rank]
        saved = np.where((q > 0.5) != old, np.abs(2 * q - 1), 0.0)
        expected += weight[:, None] * saved
    np.testing.assert_allclose(gain[path, rank], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        gain[path, rank].sum(axis=1), plan["gain"][path, rank], rtol=0, atol=1e-11
    )
    return seen


def _world(i):
    """Rebuild R9129 in site order without its layout or discovery functions."""
    seed = 9163000 + i
    rng = np.random.default_rng(seed)
    positions = rng.permutation(32)
    cuts = rng.permutation(np.arange(1, 32))
    flips = rng.integers(2, size=(31, 1))
    history = (positions >= cuts[:, None]) ^ flips
    exception = rng.integers(32, size=32)
    moved = rng.permutation(32)
    # Discovery starts at the endpoint farthest from site zero.
    order = np.argsort(positions)
    if positions[0] < 16:
        order = order[::-1]
    thresholds = np.arange(1, 33)[:, None]
    line = positions >= thresholds
    one = line.copy()
    one[np.arange(32), exception] ^= True
    two = line.copy()
    pair_rng = np.random.default_rng([seed, 2])
    for row in two:
        row[pair_rng.choice(32, size=2, replace=False)] ^= True
    half = np.stack((line, one, moved >= thresholds, two))
    change = np.concatenate((half, ~half), axis=1)
    priority = np.random.default_rng([916303, i]).permutation(32)
    weight = np.ones((2, 32), dtype=int)
    weight[0, priority[:4]] = 9
    weight[1, priority[4:8]] = 9
    return order, history, change, weight


def _choices(gain, p, seen, weights):
    """Use original unrounded rank values, then resolve ties by increasing rank."""
    current, stale = weights
    scores = np.stack(
        (
            gain.sum(axis=-1),
            (gain * current).sum(axis=-1),
            np.minimum(p, 1 - p) * current,
            (gain * stale).sum(axis=-1),
        ),
        axis=-1,
    )
    scores[seen] = -np.inf
    return np.round(scores, 12).argmax(axis=1)


def verify_trace(table, plan, values, obs):
    """Check all addresses, replies and decisions without running the service."""
    seen = _values(table, plan, values)
    ranks, waves, _ = _tables()
    bits = table["bits"]
    eq(bits @ (1 << np.arange(7, -1, -1)), np.arange(256))
    # The independent dispatch tree encodes the first reply as its low bit.
    word = bits @ (1 << np.arange(8))
    eq(ranks[0, word], table["ranks"])
    paths = (64, 4, 64)
    for key, shape in (
        ("order", (64, 32)),
        ("weight", (64, 2, 32)),
        ("change", (*paths, 32)),
        ("code", paths),
        ("log", (*paths, 8, 3)),
        ("extra", (*paths, 4, 2)),
        ("decision", (*paths, 5, 32)),
    ):
        kinds = "biu" if key in ("change", "decision") else "iu"
        if key == "weight":
            kinds = "iuf"
        if obs[key].shape != shape or obs[key].dtype.kind not in kinds:
            raise ValueError(f"Invalid {key} array")

    for i in range(64):
        order, history, change, weight = _world(i)
        eq(obs["order"][i], order)
        eq(obs["weight"][i], weight)
        eq(obs["change"][i], change)
        if "history" in obs:
            eq(obs["history"][i], history)
        address, replies, stages = np.moveaxis(obs["log"][i], -1, 0)
        if np.any((address < 0) | (address > 31)):
            raise ValueError("Invalid initial query address")
        eq(replies, np.take_along_axis(change, address.astype(int), axis=-1))
        code = replies.astype(int) @ (1 << np.arange(7, -1, -1))
        eq(obs["code"][i], code)
        eq(address, order[ranks[0, word[code]]])
        eq(stages, waves[0, word[code]])

        rank_weight = weight[:, order]
        choices = _choices(values["gain"], table["posterior"], seen, rank_weight)
        selected = choices[code]
        sites = order[selected]
        response = np.take_along_axis(change, sites, axis=-1).astype(int)
        eq(obs["extra"][i], np.stack((sites, response), axis=-1))

        initial = table["posterior"][code]
        updated = plan["after"][code[..., None], selected, response]
        posterior = np.concatenate((initial[..., None, :], updated), axis=-2)
        expected = np.round(posterior, 12) > 0.5
        decisions = obs["decision"][i]
        eq(decisions[..., order], expected)
        # Check that sampled ranks incur zero mistakes and that conversion
        # to 32-site equivalents uses actual demand, even for the stale arm.
        errors = expected != change[..., None, order]
        known = np.broadcast_to(
            table["ranks"][code][..., None, :], (*errors.shape[:-1], 8)
        )
        eq(np.take_along_axis(errors, known, axis=-1), False)
        eq(np.take_along_axis(errors[..., 1:, :], selected[..., None], axis=-1), False)
        site_errors = decisions != change[..., None, :]
        eq((site_errors * weight[0]).sum(-1) / 2, (errors @ rank_weight[0]) / 2)
