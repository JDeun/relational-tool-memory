"""Verify probe order, replica replies and joint beliefs in the three-policy run."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaypartial_exact import replay as joint
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal


def _table(plan):
    states, actions, posterior = (plan[k] for k in ("states", "actions", "posterior"))
    if (
        states.shape != (294, 5)
        or states.dtype.kind not in "iu"
        or actions.shape != (3, 294)
        or actions.dtype.kind not in "iu"
        or posterior.shape != (294, 6)
        or posterior.dtype != np.float64
    ):
        raise ValueError("Expected three policies over all 294 evidence states")
    table = np.full((9, 9, 5, 5, 5), -1, np.int16)
    # Expand each terminal state once and independently check all its possible
    # site beliefs. Empty classes have no corresponding observed site.
    terminal, samples = [], []
    for i, row in enumerate(states.tolist()):
        state = tuple(row)
        spent = sum(row) + sum(row[2:])
        if min(row) < 0 or spent > 8 or table[state] != -1:
            raise ValueError("Invalid or repeated probe state")
        table[state] = i
        if spent == 8:
            terminal.append(i)
            samples.append(np.repeat(np.arange(6), [32 - sum(row), *row]))
        elif any(
            a not in (0, 1, 2) or (a and not row[a - 1]) for a in actions[:, i].tolist()
        ):
            raise ValueError("Infeasible probe action")
    classes = np.asarray(samples, np.uint8)
    eq(posterior[np.asarray(terminal)[:, None], classes], joint(classes)[0])
    return table


def _replay(bank, plan, seed=966903):
    table = _table(plan)
    n = len(bank["old"])
    shape = (n, 3, 2, 4, 3)
    for key in ("site", "copy", "reply", "prob"):
        value = bank[key]
        eq(value.shape, (*shape, 32 if key == "prob" else 8))
        eq(value.dtype, np.float64 if key == "prob" else np.int8)
        eq(value[:, :, :, :2], value[:, :, :, 2:])
    for key, size in (("ns", (*shape, 2)), ("pages", (2,))):
        values = bank[key]
        if values.shape != size or values.dtype.kind not in "iu" or (values <= 0).any():
            raise ValueError("Invalid SQLite timing or storage")
    rng = np.random.default_rng(seed)
    expected = np.stack([rng.permutation(3) for _ in np.ndindex(shape[:-1])])
    eq(bank["schedule"], expected.reshape(shape))
    eq(np.sort(bank["order"]), np.broadcast_to(np.arange(32), (n, 32)))

    # Compute evidence classes from visit counts and conflicting observations
    # separately. Every action is checked before looking up the next reply.
    h, r, t, phase, policy = np.indices(shape, sparse=True)
    order = bank["order"][:, None, None, None, None, :]
    seen = np.zeros((*shape, 32), np.uint8)
    conflicts = np.zeros_like(seen)
    groups = np.zeros_like(seen)
    for step in range(8):
        counts = tuple((groups == k).sum(-1) for k in range(1, 6))
        action = plan["actions"][policy, table[counts]]
        ranked = np.take_along_axis(groups, order, axis=-1)
        first = np.argmax(ranked == action[..., None], axis=-1)
        site = bank["order"][h, first]
        at = (h, r, t, phase, policy, site)
        eq(groups[at], action)
        copy = seen[at]
        eq(bank["site"][..., step], site)
        eq(bank["copy"][..., step], copy)
        reply = np.where(
            phase % 2, bank["cache"][h, r, t, copy, site], bank["truth"][h, t, site]
        )
        eq(bank["reply"][..., step], reply)
        conflicts[at] += reply != bank["old"][h, site]
        seen[at] += 1
        groups[at] = seen[at] * (seen[at] + 1) // 2 + conflicts[at]

    eq(groups[:, :, :, :2], groups[:, :, :, 2:])
    eq(bank["prob"], joint(groups)[0])
    return groups


def replay(bank, plan, seed=966901):
    """Regenerate the paired cache worlds and verify their recorded probes."""
    sample = generate(history.read(9329)["route"], seed)
    original = sample["cache"]
    mask = np.random.default_rng(seed + 1).integers(2, size=(512, 32)).astype(bool)
    middle = original[:, 0].copy()
    np.copyto(middle[:, :, 1], middle[:, :, 0], where=mask[:, None, :])
    eq(bank["mask"], mask, strict=True)
    for key, value in sample.items():
        if key == "cache":
            value = np.stack((original[:, 0], middle, original[:, 1]), axis=1)
        eq(bank[key], value, strict=True)
    same = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(same.sum((1, 3)) >= 32, 1, -1))
    return _replay(bank, plan, seed + 2)
