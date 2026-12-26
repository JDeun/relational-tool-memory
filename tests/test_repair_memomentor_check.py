"""Synthetic action-only acceptance boundaries for R8235."""

import unittest

import numpy as np
from rtm_repair_memomentor_check import check


def _case():
    rng = np.random.default_rng(347)
    group, member = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    omit = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != omit[..., None]
    fixed = np.zeros(34, dtype=np.int64)
    fixed[:9] = [6, 6, 4, 5, 5, 6, 4, 5, 3]
    fixed[33] = 4
    wins = np.tile(member[:, None] < fixed, (2, 1, 1))
    # The prior loses one sentence in every family of the first language
    # on model zero. Model one falls just short of the new threshold.
    wins[0, :, 1] &= ~((group < 8) & (member == 5))
    wins[1, :, 1] &= ~((group < 7) & (member == 5))
    wins[..., 7] = (member < 4) | (member == 6)
    wins[..., 9] = (group % 2 == 0) & (member < 6)
    wins[..., 10] = member >= 6
    wins[..., 32] = (group % 2 == 1) & (member < 6)
    actions = np.broadcast_to(target[None, ..., None], (2, 128, 8, 34)).copy()
    for j, i in np.ndindex(2, 128):
        actions[j, i, (omit[j, i] + 1) % 8] ^= ~wins[j, i]
    counts = np.tile(16 * fixed, (2, 1))
    counts[:, 1] = [88, 89]
    counts[:, [9, 10, 32]] = [48, 32, 48]
    delta = np.tile(np.array([32, 16, 32, 8, 32, 48, 48]) / 128, (2, 1))
    delta[1, 3] = 7 / 128
    interval = np.repeat(delta[..., None], 2, axis=2)
    draw = np.random.default_rng(823004).integers(8, size=(4096, 2, 8))
    interval[1, 3] = np.quantile((draw[:, 0] < 7).sum(1) / 128, (0.025, 0.975))
    odd = (draw % 2).sum(axis=(1, 2))
    interval[:, 6] = np.quantile(6 * np.minimum(odd, 16 - odd) / 128, (0.025, 0.975))
    score = {
        "counts": counts,
        "rows": counts + 768,
        "rescued": np.full(2, 32),
        "lost": np.full(2, 16),
        "disagreed": np.full(2, 128),
        "fixedDirect": np.full(2, 96),
        "harmedDirect": np.full(2, 32),
        "delta": delta,
        "interval": interval,
        "improved": np.ones(2, bool),
        "repair": np.ones(2, bool),
        "internal": np.array([True, False]),
    }
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool), score


class MentorCheckTest(unittest.TestCase):
    def test_eight_not_seven_against_prior(self):
        args = _case()
        out = check(*args)
        self.assertEqual(set(out), set(args[-1]))
        self.assertTrue((out["interval"][:, 3, 0] > 0).all())
        np.testing.assert_array_equal(out["internal"], [True, False])
        args[0][~args[2]] ^= 1
        check(*args)

    def test_twelve_in_two_families_not_significant(self):
        actions, target, keep, group, restored, general, score = _case()
        # Concentrate a larger advantage in two families. Draws omitting
        # both have zero gain, so the lower bound is no longer positive.
        actions[0, ..., 1] = actions[0, ..., 0]
        for i in np.flatnonzero(group < 2):
            actions[0, i, :, 1] = target[i]
            actions[0, i, keep[0, i].argmax(), 1] ^= 1
        score["counts"][0, 1] = 84
        score["rows"][0, 1] = 852
        score["delta"][0, 3] = 12 / 128
        draw = np.random.default_rng(823004).integers(8, size=(4096, 2, 8))
        gains = 6 * (draw[:, 0] < 2).sum(axis=1)
        score["interval"][0, 3] = np.quantile(gains / 128, (0.025, 0.975))
        score["internal"][0] = False
        out = check(actions, target, keep, group, restored, general, score)
        self.assertEqual(out["interval"][0, 3, 0], 0)

    def test_disabled_general_and_restoration_required(self):
        args = _case()
        args[4][0] = args[5][1] = False
        args[-1]["repair"][:] = False
        args[-1]["internal"][:] = False
        self.assertTrue(check(*args)["improved"].all())

    def test_receipts_and_query_require_strict_gain(self):
        for arm in (3, 4):
            args = _case()
            args[0][..., arm] = args[0][..., 0]
            for key in ("counts", "rows"):
                args[-1][key][:, arm] = args[-1][key][:, 0]
            args[-1]["internal"][:] = False
            self.assertTrue(check(*args)["repair"].all())

    def test_reject_invalid_claims_and_masks(self):
        args = _case()
        for key, expected in args[-1].items():
            changed = expected.copy()
            if changed.dtype.kind == "b":
                changed.flat[0] = not changed.flat[0]
            else:
                changed.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(*args[:-1], {**args[-1], key: changed})
        args[2][1, 0].fill(True)
        with self.assertRaises(ValueError):
            check(*args)
