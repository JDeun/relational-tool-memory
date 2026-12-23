"""R9347. Independently replay partition choice, one false reply and repair."""

import numpy as np
import rtm_repair_memodaylatentgroup_audit as baseline

eq = np.testing.assert_array_equal


def _replay(episodes, totals, group, replies):
    """Use only historical evidence and the eight visible replies in each phase."""
    total, last = totals
    old = np.where(total >= last, 1, -1)
    recent = np.where(last == 0, old, np.sign(last))
    vote = np.where(recent != old, replies * recent, 0)

    def split(values, membership):
        return np.stack(
            [values[..., membership == bit].sum(-1) for bit in (0, 1)], axis=-1
        )

    institution = np.arange(32) // 16
    learned = group.astype(np.intp)
    fixed = split(vote, institution)
    inferred = split(vote, learned)
    participants = split(np.abs(vote), learned)
    prefer = np.abs(inferred).sum(-1) > np.abs(fixed).sum(-1)

    switch = np.zeros((3, 6, 7, 32), dtype=bool)
    switch[:, :, 0] = vote.sum(-1, keepdims=True) > 0
    switch[:, :, 1] = fixed[..., institution] > 0
    switch[:, :, 2] = inferred[..., learned] > 0
    switch[:, :, 3] = ((inferred >= 2) & (inferred == participants))[..., learned]
    history = episodes.astype(np.int64)
    switch[:, :, 4] = vote @ (history.T @ history) > 0
    # Method 5 defaults to old. Equal partition scores select method 1.
    switch[:, :, 6] = np.where(prefer[..., None], switch[:, :, 2], switch[:, :, 1])
    choices = np.where(switch, recent, old)
    visible = replies[:, :, None, :]
    return np.where(visible == 0, choices, visible), prefer


def check(bank, live, policy):
    """Verify the clean history first, then all seven rules across three phases."""
    group = baseline._array(policy, "group", (128, 32), np.bool_)
    sign = baseline._array(policy, "sign", (128, 3, 6, 7, 32), np.int8)
    prefer = baseline._array(policy, "prefer", (128, 3, 6), np.bool_)
    damage = baseline._array(live, "damage", (128,), np.int64)
    if np.any((damage < 0) | (damage >= 8)):
        raise ValueError("Damage must identify one of the eight observed replies")
    baseline.check(bank, live, {"group": group, "sign": sign[:, 0, :, :6]})
    for i, position in enumerate(damage):
        address = live["order"][i, position]
        original = live["probe"][i]
        corrupted = original.copy()
        corrupted[:, address] *= -1
        restored = corrupted.copy()
        restored[:, address] = original[:, address]
        eq(np.count_nonzero(corrupted != original, axis=1), 1)
        replies = np.stack((original, corrupted, restored))
        expected, preferred = _replay(
            bank["episodes"][i], bank["totals"][i], group[i], replies
        )
        eq(prefer[i], preferred, err_msg=f"Partition mismatch in stream {i}")
        eq(sign[i], expected, err_msg=f"Decision mismatch in stream {i}")
    eq(prefer[:, 0], prefer[:, 2])
    eq(sign[:, 0], sign[:, 2])
