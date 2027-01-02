"""Hand-constructed seven-state results and deliberately corrupted reports."""

import unittest

import numpy as np
from rtm_repair_memodispute_check import check


def fixture():
    rng = np.random.default_rng(245)
    group, member = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    excluded = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != excluded[..., None]
    # Each family has six slot wins and five nearest wins. The conditions
    # overlap on members 3, 4, 5, leaving three gains and two losses.
    per_family = np.zeros((2, 34), int)
    per_family[:, :9] = [6, 1, 3, 5, 5, 6, 5, 5, 0]
    per_family[1, 4] = 6
    per_family[:, 33] = 4
    perfect = member[None, :, None] < per_family[:, None]
    perfect[:, :, 7] = member >= 3
    perfect[:, :, 9] = (member < 4) & (group % 2 == 0)
    perfect[:, :, 32] = (member < 4) & (group % 2 == 1)
    actions = np.broadcast_to(target[None, ..., None], (2, 128, 8, 34)).copy()
    # Every non-perfect sentence gets exactly one of seven wrong.
    for model in range(2):
        for i in range(128):
            r = (excluded[model, i] + 1) % 8
            actions[model, i, r] ^= ~perfect[model, i]
    actions[~keep] ^= 1
    counts = 16 * per_family
    counts[:, [9, 32]] = 32
    delta = np.tile(np.array([1, 1, 2, 5, 3, 6, 4]) / 8, (2, 1))
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draw = np.random.default_rng(819104).integers(8, size=(4096, 2, 8))
    odd = (draw % 2).mean(axis=(1, 2))
    best = 0.5 * np.maximum(odd, 1 - odd)
    interval[:, 6] = np.quantile(0.75 - best, [0.025, 0.975])
    score = {
        "counts": counts,
        "rows": 6 * 128 + counts,
        "rescued": np.array([48, 48]),
        "lost": np.array([32, 32]),
        "delta": delta,
        "interval": interval,
        "improved": np.array([True, True]),
        "repair": np.array([True, True]),
        "internal": np.array([True, False]),
        "extra": 8196,
    }
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool), score


class TestDisputeCheck(unittest.TestCase):
    def test_distinct_masks_and_best_direct(self):
        args = fixture()
        result = check(*args)
        self.assertEqual(set(result), set(args[-1]) - {"extra"})
        for name, value in result.items():
            np.testing.assert_array_equal(value, args[-1][name])
        args[0][~args[2]] ^= 1
        check(*args)

    def test_independent_preservation_gate(self):
        args = fixture()
        args[4][0] = False
        args[5][1] = False
        args[-1]["repair"][:] = False
        args[-1]["internal"][:] = False
        np.testing.assert_array_equal(check(*args)["improved"], True)

    def test_language_stratification_and_zero_lower_bound(self):
        args = fixture()
        actions, target, keep, group, _, _, score = args
        # Both leads equal eight. A gain of one in every English family is
        # stable. Gaining four in just two families gives a zero lower bound.
        korean = group >= 8
        actions[0, korean, :, 6] = actions[0, korean, :, 0]
        actions[1, :, :, 6] = actions[1, :, :, 0]
        perfect = ((actions[1, :, :, 0] == target) | ~keep[1]).all(axis=1)
        for family in (0, 1):
            rows = np.flatnonzero((group == family) & perfect)[:4]
            actions[1, rows, keep[1, rows].argmax(axis=1), 6] ^= 1
        score["counts"][:, 6] = 88
        score["rows"][:, 6] = 6 * 128 + 88
        score["delta"][:, 0] = 8 / 128
        score["interval"][0, 0] = 8 / 128
        draw = np.random.default_rng(819104).integers(8, size=(4096, 2, 8))
        gain = 4 * (draw[:, 0] < 2).sum(1)
        score["interval"][1, 0] = np.percentile(gain / 128, [2.5, 97.5])
        score["improved"][1] = False
        out = check(*args)
        self.assertEqual(out["interval"][1, 0, 0], 0)
        self.assertTrue(out["repair"].all())

    def test_all_fields_detect_corruption(self):
        args = fixture()
        for name, values in args[-1].items():
            if name == "extra":
                continue
            bad = values.copy()
            if bad.dtype.kind == "b":
                bad.flat[-1] = not bad.flat[-1]
            else:
                bad.flat[-1] += 1
            with self.subTest(name=name), self.assertRaises(AssertionError):
                check(*args[:-1], {**args[-1], name: bad})

    def test_bad_layout(self):
        for i in range(6):
            args = list(fixture())
            if i in (0, 1):
                args[i].flat[0] = 2
            elif i in (2, 3):
                args[i].flat[0] ^= 1
            else:
                args[i] = args[i].astype(int)
            with self.subTest(i=i), self.assertRaises(ValueError):
                check(*args)
