"""Independent delivery audit from public catalogues and prompt strings."""

from itertools import product

import numpy as np
from rtm_repair_memodaycontext_text import bank


def _codes(value, shape, lo=0, hi=7):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "iu" or (x < lo).any() or (x > hi).any():
        raise ValueError(f"Expected integer codes in [{lo}, {hi}] with shape {shape}")
    return x


def _recover(episodes, split):
    """Identify the regular and corrupted supplier by a two-key dictionary."""
    prefix = split + "_"
    catalog = _codes(episodes[prefix + "offers"], (32, 4, 8))
    archive = _codes(episodes[prefix + "archive"], (32, 8))
    sku = _codes(episodes[prefix + "sku"], (32,), 4, 7)
    replies = _codes(episodes[prefix + "observed"], (32, 2))
    altered = _codes(episodes[prefix + "changed"], (32, 2))
    original = np.empty((32, 2), dtype=np.int64)
    corrupt = np.empty_like(original)
    for i, offers in enumerate(catalog):
        schedule = {tuple(row[:2]): row for row in offers}
        a, b = set(offers[:, 0]), set(offers[:, 1])
        if len(a) != 2 or len(b) != 2 or set(schedule) != set(product(a, b)):
            raise AssertionError("Each of four reply pairs must identify one provider")
        if any(len(set(col)) != 4 for col in offers[:, 2:].T):
            raise AssertionError("Non-diagnostic supplier days must be distinct")
        history = archive[i]
        previous = schedule.get(tuple(history[:2]))
        if previous is None or not np.array_equal(
            np.flatnonzero(previous != history), [sku[i]]
        ):
            raise AssertionError("Expected one exception at the requested item")
        personal = history[sku[i]]
        if personal in offers[:, sku[i]]:
            raise AssertionError("Exception collides with a supplier day")
        if np.count_nonzero(replies[i] != altered[i]) != 1:
            raise AssertionError("Exactly one response must change")
        for response, out in ((replies[i], original), (altered[i], corrupt)):
            supplier = schedule.get(tuple(response))
            if supplier is None:
                raise AssertionError("Unrecognized reply pair")
            out[i] = personal, supplier[sku[i]]
    np.testing.assert_array_equal(_codes(episodes[split], (32, 2)), original)
    if split == "test":
        np.testing.assert_array_equal(_codes(episodes["wrong"], (32, 2)), corrupt)
        np.testing.assert_array_equal(_codes(episodes["restored"], (32, 2)), original)
    return original


def _prompts(public):
    train, test = bank("train"), bank("test")
    if len(train) != 128 or len(test) != 256 or len(set(train + test)) != 384:
        raise AssertionError("Expected disjoint unique train and test prompts")
    np.testing.assert_array_equal(public["trainPrompts"], train)
    shuffled = np.asarray(public["prompts"])
    if shuffled.shape != (256,) or set(shuffled.tolist()) != set(test):
        raise AssertionError("Test prompts must be a permutation of the text bank")
    return {text: row for row, text in enumerate(shuffled)}, test


def check(public, episodes, prediction):
    """Return all-row and same-destination paired accuracy, averaged over seeds."""
    lookup, test = _prompts(public)
    train_days = _recover(episodes, "train")
    test_days = _recover(episodes, "test")
    # Within a language and wording, bank orders flip first and city last.
    # The first city retains its promise on flip 0 and the second on flip 1.
    expected = np.tile(train_days[:, [0, 1, 1, 0]].T, (32, 1))
    np.testing.assert_array_equal(_codes(episodes["trainY"], (128, 32)), expected)
    days = _codes(prediction, (2, 3, 13, 256, 32))
    all_hits = np.zeros((2, 13), dtype=np.int64)
    pair_hits = np.zeros_like(all_hits)
    for start in range(0, len(test), 4):
        for city in (0, 1):
            row = lookup[test[start + city]]
            opposite = lookup[test[start + 2 + city]]
            first = days[..., row, :] == test_days[:, city]
            second = days[..., opposite, :] == test_days[:, 1 - city]
            all_hits += first.sum(axis=(1, 3)) + second.sum(axis=(1, 3))
            pair_hits += (first & second).sum(axis=(1, 3))
    return np.stack((all_hits / (3 * 256 * 32), pair_hits / (3 * 128 * 32)))
