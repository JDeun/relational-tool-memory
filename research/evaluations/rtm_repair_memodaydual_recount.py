"""R8538. Replay paired delivery decisions and decompose joint-write changes."""

import re

import numpy as np
from rtm_repair_memodaycontext_recount import _codes, _recover

_SHAPE = (2, 3, 19, 256, 32)


def _notices(split):
    from rtm_repair_memodaydual_text import bank, places

    return bank(split), places(split)


def _order(public, split):
    train = split == "train"
    raw, marked, opposite = (
        ("trainPrompts", "trainMarked", "trainOpposite")
        if train
        else ("prompts", "marked", "opposite")
    )
    prompts, pairs = _notices(split)
    n = 128 if train else 256
    if len(prompts) != n or len(set(prompts)) != n or len(pairs) != n:
        raise AssertionError("Unexpected notice bank")
    for key in (raw, marked, opposite):
        if np.shape(public[key]) != (n,):
            raise ValueError(f"Invalid {key} layout")
    row = {text: i for i, text in enumerate(public[raw])}
    if set(row) != set(prompts):
        raise AssertionError(f"Missing or repeated {split} notice")
    order = np.array([row[text] for text in prompts])
    if train:
        np.testing.assert_array_equal(order, np.arange(n))

    expected = []
    for i, text in enumerate(prompts):
        pair = pairs[i]
        if len(pair) != 2 or len(set(pair)) != 2:
            raise AssertionError("A policy requires two locations")
        parts = re.split("(" + "|".join(map(re.escape, pair)) + ")", text)
        if len(parts) != 7 or set(parts[1:4:2]) != set(pair):
            raise AssertionError("Invalid policy mentions")
        left, right, city = parts[1::2]
        flip = parts.copy()
        flip[1], flip[3] = right, left
        move = parts.copy()
        move[5] = right if city == left else left
        if "".join(flip) != prompts[i ^ 2] or "".join(move) != prompts[i ^ 1]:
            raise AssertionError("Unpaired policy or destination")
        requested, other = (
            ("대상 지역", "다른 지역")
            if any("가" <= c <= "힣" for c in city)
            else ("Requested Region", "Other Region")
        )
        parts[1::2] = [
            requested if place == city else other for place in (left, right, city)
        ]
        expected.append("".join(parts))
    expected = np.asarray(expected)
    np.testing.assert_array_equal(np.asarray(public[marked])[order], expected)
    swapped = np.asarray(public[opposite])[order]
    np.testing.assert_array_equal(swapped, expected[np.arange(n) ^ 2])
    np.testing.assert_array_equal(swapped, expected[np.arange(n) ^ 1])
    return order


def check(public, episodes, prediction):
    """Return seed-mean accuracy by overall/paired, model and reader."""
    _order(public, "train")
    order = _order(public, "test")
    if set(public["trainPrompts"]).intersection(public["prompts"]):
        raise AssertionError("Training and evaluation prompts overlap")
    train = _recover(episodes, "train")
    test = _recover(episodes, "test")
    expected = np.tile(train.T[[0, 1, 1, 0]], (32, 1))
    np.testing.assert_array_equal(_codes(episodes["trainY"], (128, 32)), expected)
    days = _codes(prediction, _SHAPE)
    # Canonical groups contain the two requested cities followed by the
    # same two cities with the policy mentions exchanged.
    before = order.reshape(-1, 4)[:, :2].ravel()
    after = order.reshape(-1, 4)[:, 2:].ravel()
    hit_before = days.take(before, axis=3) == np.tile(test.T, (64, 1))
    hit_after = days.take(after, axis=3) == np.tile(test.T[::-1], (64, 1))
    axes = (1, 3, 4)
    overall = (hit_before.sum(axis=axes) + hit_after.sum(axis=axes)) / (3 * 256 * 32)
    paired = (hit_before & hit_after).mean(axis=axes)
    return np.stack((overall, paired))


def effects(prediction, target, candidates):
    """Count exact-day rescues, losses and invalid choices per model and seed."""
    days = _codes(prediction, _SHAPE)
    target = _codes(target, (256, 32))
    pair = _codes(candidates, (32, 2))
    if (pair[:, 0] == pair[:, 1]).any() or not (
        (target == pair[:, 0]) | (target == pair[:, 1])
    ).all():
        raise ValueError("Each day must be one of two distinct candidates")
    joint = days[:, :, 13]
    correct = joint == target
    outside = (joint != pair[:, 0]) & (joint != pair[:, 1])

    def count(event):
        return event.sum(axis=(-2, -1), dtype=np.int64)

    result = {
        "outside": count(outside),
        "wrong": count(~correct),
        "wrongCandidate": count(~correct & ~outside),
    }
    for name, reader in (("scalar", 0), ("additive", 18)):
        alternative = days[:, :, reader]
        right = alternative == target
        result[name + "Disagree"] = count(joint != alternative)
        result[name + "Fixed"] = count(~right & correct)
        result[name + "Harmed"] = count(right & ~correct)
        result[name + "Wrong"] = count(~right)
    return result
