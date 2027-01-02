"""R9434. Rebuild the ranked panels, signed evidence and six policies."""

from math import lcm

import numpy as np
from rtm_repair_memodaycompact_audit import _posterior
from rtm_repair_memodaylatentgroup_audit import _array, _group

eq = np.testing.assert_array_equal


def _history(seed):
    """Regenerate signed counts and incidents without constructing the store."""
    source, latent = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(source)
    base = rng.choice([-1, 1], size=32)
    affected = np.concatenate([s + rng.choice(16, 8, replace=False) for s in (0, 16)])
    tie = rng.permutation(32)
    # Physical key order is randomized before noise is drawn. It cancels after
    # joining both actions to their logical codes.
    rng.integers(2, size=(4096, 32), dtype=np.int8)
    signed = np.where(rng.random((4096, 32)) < 0.2, -base, base)
    signed[-8:, affected] *= -1
    totals = np.stack((signed.sum(0), signed[-8:].sum(0)))

    rng = np.random.default_rng(latent)
    membership = np.concatenate([rng.permutation(16) < 8 for _ in range(2)])
    for _ in range(2):
        rng.permutation(16)  # The second, rotated partition is not public.
    changes = 2 * rng.integers(2, size=(32, 2)) - 1
    episodes = changes[:, membership.astype(int)]
    episodes[rng.random((32, 32)) < 0.15] *= -1
    return totals, tie, episodes


def _worlds(seed, totals, tie):
    total, recent = totals
    old = np.where(total - recent < 0, -1, 1)
    now = np.where(recent, np.sign(recent), old)
    rank = np.array(
        sorted(range(32), key=lambda a: (now[a] == old[a], -abs(recent[a]), tie[a]))
    )
    position = np.argsort(rank)
    rng = np.random.default_rng([seed, 594])
    panels = [rank[:8], rng.choice(32, 8, replace=False)]
    for count in (4, 2):
        offsets = [
            8 * j + rng.choice(8, count, replace=False) for j in range(8 // count)
        ]
        panels.append(rank[np.concatenate(offsets)])

    first = position < 8
    second = (position >= 8) & (position < 16)
    shifted = np.stack(
        (
            np.zeros(32, dtype=bool),
            second,
            first,
            first | second,
            (position >= 10) & (position < 18),
            (position >= 16) & (position < 24),
            rng.random(32) < 0.5,
        )
    )
    truth = np.where(shifted, -old, old)
    fault = rng.random(32) < 0.125
    return old, now, rank, np.stack(panels), truth, fault


def _controls(old, now, rank, sites, masks, replies):
    """Predict from the eight replies alone, with shape world x phase x arm x site."""
    # Each sampled position casts +1 for switching its block and -1 for keeping.
    changed = replies != old[sites]
    block = np.argsort(rank) // 8
    same = block[sites, None] == block[None, :]
    flip = (2 * changed - 1) @ same > 0
    majority = np.where(flip, -old, old)
    override = np.broadcast_to(old, majority.shape).copy()
    override[..., sites] = replies
    majority[..., sites] = replies
    word = changed @ (1 << np.arange(8))
    fixed = _posterior(old, now, sites, masks)[word]
    keep = np.broadcast_to(old, majority.shape)
    ignore = np.zeros_like(keep)
    return 4 + 4 * np.stack((keep, ignore, override, majority, fixed), axis=-2)


def _mixture(old, rank, sites, replies):
    """Compute exact posterior marginals by interval sums and block products."""
    position = np.argsort(rank)
    votes = np.zeros((*replies.shape[:-1], 32), dtype=np.int64)
    votes[..., position[sites]] = np.where(replies == old[sites], -1, 1)
    lengths = range(4, 33, 4)
    # Equal prior weights cancel. Even 8 * 4 * scale * 7**8 fits in int64.
    scale = lcm(16, *(8 * (33 - length) for length in lengths))
    unchanged = (votes < 0).sum(-1, keepdims=True)
    mass = scale * (7**unchanged + 4**8)
    # Independent sites have posterior flip ticks 1, 4 or 7.
    flipped = (scale // 8) * 4**8 * (4 + 3 * votes)

    # Marginalize each independent block locally, then multiply the four
    # evidences. Fix one block to flipped for its joint numerator.
    blocks = votes.reshape(*votes.shape[:-1], 4, 8)
    yes = 7 ** (blocks > 0).sum(-1)
    either = yes + 7 ** (blocks < 0).sum(-1)
    product = either.prod(-1, keepdims=True)
    mass += (scale // 16) * product
    flipped += (scale // 16) * ((product // either) * yes).repeat(8, axis=-1)

    # Flipping an interval changes the number of matches by its signed vote
    # sum. Accumulate each start's weight at its two boundaries only.
    prefix = np.zeros((*votes.shape[:-1], 33), dtype=np.int64)
    prefix[..., 1:] = votes.cumsum(-1)
    edges = np.zeros_like(prefix)
    for length in lengths:
        matches = unchanged + prefix[..., length:] - prefix[..., :-length]
        weight = (scale // (8 * (33 - length))) * 7**matches
        mass += weight.sum(-1, keepdims=True)
        edges[..., :-length] += weight
        edges[..., length:] -= weight
    flipped += edges[..., :-1].cumsum(-1)

    left = np.where(old[rank] > 0, mass - flipped, flipped)
    floor, remainder = np.divmod(8 * left, mass)
    up = (2 * remainder > mass) | ((2 * remainder == mass) & (floor % 2 == 1))
    return (floor + up)[..., position]


def check(bank, raw, policy):
    """Verify all history draws, panels, repairs and observational equivalence."""
    route = _array(bank, "route", (32, 2), np.int32)
    codes = np.random.default_rng(932302).choice(10**6, (16, 2), replace=False)
    eq(route, np.tile(codes, (2, 1)))
    fields = (
        ("totals", (2, 32), np.int64),
        ("tie", (32,), np.int64),
        ("episodes", (32, 32), np.int8),
        ("old", (32,), np.int8),
        ("rank", (32,), np.int64),
        ("sample", (4, 8), np.int64),
        ("truth", (7, 32), np.int8),
        ("fault", (32,), np.bool_),
    )
    for key, tail, dtype in fields:
        _array(bank, key, (128, *tail), dtype)
    order = _array(raw, "order", (128, 28), np.int64)
    observed = _array(raw, "observed", (128, 7, 4, 4, 8), np.int8)
    tick = _array(policy, "tick", (128, 7, 4, 4, 6, 32), np.uint8)
    if np.any(tick > 8):
        raise ValueError("Probability tick above eight")
    eq(tick[:, :, :, :2], tick[:, :, :, 2:])
    schedule = np.random.default_rng(943101)
    for i in range(128):
        eq(order[i], schedule.permutation(28))
        seed = 9430000 + i
        totals, tie, episodes = _history(seed)
        old, now, rank, sample, truth, fault = _worlds(seed, totals, tie)
        values = totals, tie, episodes, old, rank, sample, truth, fault
        for (key, _, _), value in zip(fields, values, strict=True):
            eq(bank[key][i], value, err_msg=f"{key} in history {i}")
        clean = truth[:, sample]
        noisy = np.where(fault[sample], -clean, clean)
        replies = np.stack((clean, noisy, clean, noisy), axis=2)
        eq(observed[i], replies, err_msg=f"Physical replies in history {i}")
        masks = np.stack((np.arange(32) < 16, _group(episodes)))
        seen = {}
        for panel, sites in enumerate(sample):
            baseline = _controls(old, now, rank, sites, masks, replies[:, panel])
            eq(tick[i, :, panel, :, :5], baseline, err_msg=f"Controls {i}, {panel}")
            mixture = _mixture(old, rank, sites, replies[:, panel])
            eq(tick[i, :, panel, :, 5], mixture, err_msg=f"Mixture {i}, {panel}")
            # A world or phase label may not change the interval prediction.
            # Canonicalize evidence so equivalent panels also agree.
            sort = sites.argsort()
            for world, phase in np.ndindex(7, 4):
                bits = replies[world, panel, phase, sort]
                key = (sites[sort].tobytes(), bits.tobytes())
                actual = tick[i, world, panel, phase, 5]
                if key in seen:
                    eq(actual, seen[key], err_msg=f"Identical evidence in history {i}")
                else:
                    seen[key] = actual
