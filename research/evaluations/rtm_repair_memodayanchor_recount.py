"""R8531. Check anonymized policy pairs and recount all three decoding paths."""

import re

import numpy as np
from rtm_repair_memodayanchor_text import bank, places
from rtm_repair_memodaycontext_recount import _codes, _recover


def _bindings(split, prompts):
    """Construct the two markings by binding each literal place to the query."""
    pairs = places(split)
    marked, opposite = [], []
    for i, (text, pair) in enumerate(zip(prompts, pairs, strict=True)):
        if len(pair) != 2 or pair[0] == pair[1]:
            raise AssertionError("Expected two different locations")
        parts = re.split("(" + "|".join(map(re.escape, pair)) + ")", text)
        if len(parts) != 7 or {parts[1], parts[3]} != set(pair):
            raise AssertionError("Each region must have its own policy mention")
        left, right, target = parts[1::2]
        other = right if target == left else left
        # A flip switches just the policy mentions. A destination change
        # switches only the last reference, keeping both policies fixed.
        flip = parts.copy()
        flip[1], flip[3] = right, left
        moved = parts.copy()
        moved[5] = other
        if prompts[i ^ 2] != "".join(flip) or prompts[i ^ 1] != "".join(moved):
            raise AssertionError("Unexpected crossed policy or destination")
        korean = any("가" <= c <= "힣" for c in target)
        requested, partner = (
            ("대상 지역", "다른 지역")
            if korean
            else ("Requested Region", "Other Region")
        )
        parts[5] = requested
        names = {target: requested, other: partner}
        parts[1], parts[3] = names[left], names[right]
        marked.append("".join(parts))
        parts[1], parts[3] = parts[3], parts[1]
        opposite.append("".join(parts))
    return np.array(marked), np.array(opposite)


def _positions(public, split):
    train = split == "train"
    prompts = bank(split)
    n = 128 if train else 256
    raw, marked, opposite = (
        ("trainPrompts", "trainMarked", "trainOpposite")
        if train
        else ("prompts", "marked", "opposite")
    )
    actual = np.asarray(public[raw])
    if (
        actual.shape != (n,)
        or len(prompts) != n
        or len(set(prompts)) != n
        or set(actual) != set(prompts)
    ):
        raise AssertionError(f"Expected a complete, unique {split} bank")
    positions = {text: i for i, text in enumerate(actual)}
    rows = np.array([positions[text] for text in prompts])
    if train:
        np.testing.assert_array_equal(rows, np.arange(n))
    left, right = _bindings(split, prompts)
    if np.shape(public[marked]) != (n,) or np.shape(public[opposite]) != (n,):
        raise ValueError("Invalid marked prompt layout")
    np.testing.assert_array_equal(np.asarray(public[marked])[rows], left)
    np.testing.assert_array_equal(np.asarray(public[opposite])[rows], right)
    np.testing.assert_array_equal(right, left[np.arange(n) ^ 2])
    np.testing.assert_array_equal(right, left[np.arange(n) ^ 1])
    return rows


def check(public, episodes, prediction):
    """Return accuracy by path, metric (all, paired), backbone and reader."""
    _positions(public, "train")
    order = _positions(public, "test")
    if set(public["trainPrompts"]).intersection(public["prompts"]):
        raise AssertionError("A training notice appears in evaluation")
    train = _recover(episodes, "train")
    test = _recover(episodes, "test")
    rule = np.array([[0, 1], [1, 0]])
    expected = np.tile(train.T[rule].reshape(4, 32), (32, 1))
    np.testing.assert_array_equal(_codes(episodes["trainY"], (128, 32)), expected)
    days = _codes(prediction, (3, 2, 3, 13, 256, 32))
    # Undo the shuffle, then keep the destination fixed when pairing flips.
    canonical = days.take(order, axis=4).reshape(3, 2, 3, 13, 64, 2, 2, 32)
    hits = canonical == test.T[rule]
    all_rows = hits.mean(axis=(2, 4, 5, 6, 7))
    both = hits.all(axis=5).mean(axis=(2, 4, 5, 6))
    return np.stack((all_rows, both), axis=1)
