"""R8234–35. Separate correct rule selection from correct downstream decisions."""

import numpy as np


def _validate(scores, reply, target, keep, actions, group, states):
    if (
        scores.shape != (2, 128, 2, 8, 3, 8)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite candidate scores for both reports")
    for x, shape in ((reply, (2, 128)), (target, (128, 8))):
        if x.shape != shape or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError("Expected binary integer replies and targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=-1) == 7).all()
    ):
        raise ValueError("Keep exactly seven states per wording and model")
    if actions.shape != (2, 128, 8, 34) or actions.dtype.kind != "b":
        raise ValueError("Expected Boolean decisions of 34 readers")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 families of eight wordings each")
    if (
        states.shape != (2, 128, 8)
        or states.dtype.kind not in "iu"
        or not (np.sort(states, axis=-1) == np.arange(8)).all()
    ):
        raise ValueError("Each wording must contain every canonical state once")


def routing(scores, reply, target, keep, actions, group, states, *, seed=823004):
    """Match seven retained truths to signed predicates in presentation order."""
    _validate(scores, reply, target, keep, actions, group, states)
    q = states >= 4
    main = (states & 2) != 0
    partner = (states & 1) != 0
    positive = np.stack((q, main, partner, main == partner), axis=-1)
    candidates = np.stack((~positive, positive), axis=-1).reshape(2, 128, 8, 8)
    matches = ((candidates == target[None, :, :, None]) | ~keep[..., None]).all(axis=2)
    if not (matches.sum(axis=-1) == 1).all():
        raise ValueError("Retained targets must identify one signed rule")
    label = matches.argmax(axis=-1)
    branch = scores[np.arange(2)[:, None], np.arange(128), reply]
    chosen = branch.argmax(axis=-1) == label[..., None, None]
    selected = (chosen | ~keep[..., None]).all(axis=2)
    correct = ((actions[..., :3] == target[None, :, :, None]) | ~keep[..., None]).all(
        axis=2
    )
    joint = np.stack(
        (
            selected & correct,
            selected & ~correct,
            ~selected & correct,
            ~selected & ~correct,
        ),
        axis=-1,
    )

    pair = np.stack((selected, correct), axis=-1).astype(np.int64)
    gains = pair[:, :, 0] - pair[:, :, 1]
    family = gains[:, group.argsort()].reshape(2, 16, 8, 2).sum(axis=2)
    draws = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    samples = family[:, draws.reshape(4096, 16)].sum(axis=2) / 128
    interval = np.quantile(samples, (0.025, 0.975), axis=1).transpose(1, 2, 0)
    lead = gains.sum(axis=1)
    passed = (lead >= 8) & (interval[..., 0] > 0)
    return {
        "label": label,
        "selected": selected.sum(axis=1),
        "selectedRows": (chosen & keep[..., None]).sum(axis=(1, 2)),
        "joint": joint.sum(axis=1),
        "delta": lead / 128,
        "interval": interval,
        "betterSelection": passed[:, 0],
        "betterAction": passed[:, 1],
    }


def replay(scores, reply, target, keep, actions, group, states, *, seed=823004):
    """Replay with explicit truth-table masks and accumulated per-word counts."""
    _validate(scores, reply, target, keep, actions, group, states)
    # Bit i encodes the truth at canonical state i. The final positive rule
    # holds for states 0, 3, 4, 7, when the two change indicators agree.
    patterns = np.array([0x0F, 0xF0, 0x33, 0xCC, 0x55, 0xAA, 0x66, 0x99])
    label = np.empty((2, 128), np.int64)
    rows = np.zeros((2, 3), np.int64)
    joint = np.zeros((2, 3, 4), np.int64)
    differences = np.zeros((2, 128, 2), np.int64)
    for m, i in np.ndindex(2, 128):
        ix = np.flatnonzero(keep[m, i])
        place = 1 << states[m, i, ix].astype(np.int64)
        observed = place @ target[i, ix].astype(np.int64)
        possible = np.flatnonzero((patterns & place.sum()) == observed)
        if len(possible) != 1:
            raise ValueError("Cannot recover a unique signed rule")
        rule = label[m, i] = possible[0]
        branch = scores[m, i, reply[m, i], ix]
        tied = branch == branch.max(axis=-1, keepdims=True)
        first = np.where(tied, np.arange(8), 8).min(axis=-1)
        right = (first == rule).sum(axis=0)
        rows[m] += right
        outputs = (actions[m, i, ix, :3] == target[i, ix, None]).sum(axis=0)
        for arm in range(3):
            category = 2 * int(right[arm] != 7) + int(outputs[arm] != 7)
            joint[m, arm, category] += 1
        for metric, count in enumerate((right, outputs)):
            differences[m, i, metric] = int(count[0] == 7) - int(count[1] == 7)

    draw = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    counts = np.column_stack(
        [(draw[:, g // 8] == g % 8).sum(axis=1) for g in range(16)]
    )
    resampled = counts[:, group] @ differences
    interval = np.percentile(resampled / 128, [2.5, 97.5], axis=1).transpose(1, 2, 0)
    delta = differences.mean(axis=1)
    return {
        "label": label,
        "selected": joint[..., :2].sum(axis=-1),
        "selectedRows": rows,
        "joint": joint,
        "delta": delta,
        "interval": interval,
        "betterSelection": (delta[:, 0] >= 8 / 128) & (interval[:, 0, 0] > 0),
        "betterAction": (delta[:, 1] >= 8 / 128) & (interval[:, 1, 0] > 0),
    }
