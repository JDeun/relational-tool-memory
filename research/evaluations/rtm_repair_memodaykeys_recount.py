"""R8545. Recount exact-day decisions and identify policy-reversal behavior."""

import re

import numpy as np
from rtm_repair_memodaycontext_recount import _codes, _recover

_SHAPE = (2, 3, 23, 256, 32)


def _notices(split):
    from rtm_repair_memodaykeys_text import bank, places

    return bank(split), places(split)


def _order(public, split):
    """Replay the region bindings independently of the anonymizer."""
    names, cities = _notices(split)
    n = 128 if split == "train" else 256
    raw, marked, opposite = (
        ("trainPrompts", "trainMarked", "trainOpposite")
        if split == "train"
        else ("prompts", "marked", "opposite")
    )
    if any(np.shape(public[k]) != (n,) for k in (raw, marked, opposite)):
        raise ValueError("Unexpected notice shape")
    index = {text: i for i, text in enumerate(public[raw])}
    if (
        len(names) != n
        or len(cities) != n
        or len(index) != n
        or set(index) != set(names)
    ):
        raise AssertionError("Expected one copy of each notice")
    rows = np.array([index[text] for text in names])
    if split == "train":
        np.testing.assert_array_equal(rows, np.arange(n))
    for i, (text, pair) in enumerate(zip(names, cities, strict=True)):
        if len(pair) != 2 or len(set(pair)) != 2:
            raise AssertionError("Expected two distinct locations")
        parts = re.split("(" + "|".join(map(re.escape, pair)) + ")", text)
        if len(parts) != 7 or set(parts[1:4:2]) != set(pair):
            raise AssertionError("Unclear region assignments")
        left, right, destination = parts[1::2]
        parts[5] = right if destination == left else left
        if "".join(parts) != names[i ^ 1]:
            raise AssertionError("Destination swap has changed the notice")
        parts[1::2] = right, left, destination
        if "".join(parts) != names[i ^ 2]:
            raise AssertionError("Policy swap has changed the notice")
        requested, other = (
            ("대상 지역", "다른 지역")
            if any("가" <= c <= "힣" for c in destination)
            else ("Requested Region", "Other Region")
        )
        # The last transformation above left the policy mentions reversed.
        parts[1::2] = [requested if c == destination else other for c in parts[1::2]]
        if public[opposite][rows[i]] != "".join(parts):
            raise AssertionError("Incorrect opposite binding")
        parts[1], parts[3] = parts[3], parts[1]
        if public[marked][rows[i]] != "".join(parts):
            raise AssertionError("Incorrect destination binding")
    return rows


def check(public, episodes, prediction):
    """Return seed-averaged accuracy by overall/paired, model and arm."""
    _order(public, "train")
    rows = _order(public, "test")
    if set(public["trainPrompts"]).intersection(public["prompts"]):
        raise AssertionError("Training and evaluation notices overlap")
    train = _recover(episodes, "train")
    test = _recover(episodes, "test")
    policy = np.array([0, 1, 1, 0])
    np.testing.assert_array_equal(
        _codes(episodes["trainY"], (128, 32)), np.tile(train.T[policy], (32, 1))
    )
    days = _codes(prediction, _SHAPE)
    # For destination one, trust and ignore are displayed in reverse order.
    blocks = rows.reshape(-1, 4)
    trust, ignore = blocks[:, [0, 3]], blocks[:, [2, 1]]
    a = days.take(trust.ravel(), axis=3) == test[:, 0]
    b = days.take(ignore.ravel(), axis=3) == test[:, 1]
    axes = (1, 3, 4)
    return np.stack(((a.sum(axes) + b.sum(axes)) / (3 * 8192), (a & b).mean(axes)))


def effects(prediction, target, candidates, rows):
    """Return exact counts for each model and seed across 8192 days or 4096 pairs."""
    days = _codes(prediction, _SHAPE)
    target = _codes(target, (256, 32))
    a, b = _codes(candidates, (32, 2)).T
    indices = _codes(rows, (32, 2, 2, 2), hi=255)
    trust, ignore = indices.reshape(-1, 2).T
    if len(np.unique(indices)) != 256 or (a == b).any():
        raise ValueError("Expected a complete grid and distinct candidate days")
    if (target[trust] != a).any() or (target[ignore] != b).any():
        raise ValueError("Displayed target does not match requested policy")

    def count(event):
        return event.sum(axis=(-2, -1), dtype=np.int64)

    primary = days[:, :, 13]
    hit = primary == target
    outside = (primary != a) & (primary != b)
    left, right = primary[..., trust, :], primary[..., ignore, :]
    result = {
        "outside": count(outside),
        "wrong": count(~hit),
        "wrongCandidate": count(~hit & ~outside),
        "correctBoth": count((left == a) & (right == b)),
        "swappedBoth": count((left == b) & (right == a)),
        "alwaysTrust": count((left == a) & (right == a)),
        "alwaysIgnore": count((left == b) & (right == b)),
        "outsidePair": count(outside[..., trust, :] | outside[..., ignore, :]),
    }
    for name, arm in (
        ("scalar", 0),
        ("swapValues", 19),
        ("equalKeys", 20),
        ("massChoice", 21),
    ):
        other = days[:, :, arm]
        correct = other == target
        result[name + "Disagree"] = count(primary != other)
        result[name + "Fixed"] = count(hit & ~correct)
        result[name + "Harmed"] = count(~hit & correct)
        result[name + "Wrong"] = count(~correct)
    return result
