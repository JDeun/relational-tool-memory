"""Synthetic checks of two-slot survey budgets and conditional delivery accuracy."""

import unittest

import numpy as np
from rtm_repair_memodayprior_math import blind, verify_masks


def _public():
    prior = np.random.default_rng(48).integers(2, size=(2, 512, 8, 2))
    return {
        "repairs": np.zeros((2, 512, 8, 16), dtype=np.int64),
        "prior": prior,
        "current": prior.copy(),
    }


class TestSurvey(unittest.TestCase):
    def test_threshold_ties_and_fill(self):
        data = _public()
        # Both changed is equivalent to both unchanged. One changed is not.
        data["current"][0, 0, :3, 0] ^= 1
        data["current"][0, 0, 4] ^= 1
        for j, k in enumerate([16, 16, 15, 2, 3, 3, 3, 1]):
            data["repairs"][0, 0, j, :k] = 1
        data["current"][0, 1, :, 1] ^= 1
        data["current"][0, 1, 3, 0] ^= 1
        data["repairs"][0, 1, :, :4] = 1
        data["repairs"][1, 0, 7, :3] = 1
        mask = verify_masks(data)
        self.assertEqual(mask.shape, (5, 2, 512, 8))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertTrue((mask.sum(axis=-1) <= 2).all())
        self.assertFalse(mask[2].any())
        self.assertFalse(mask[:2, :, 2:].any())
        for arm, env, batch, want in (
            (0, 0, 0, [4, 5]),
            (1, 0, 0, [0, 1]),
            (0, 0, 1, [0, 3]),
            (1, 0, 1, [0, 1]),
            (4, 0, 1, [3]),
            (0, 1, 0, [7]),
            (1, 1, 0, [7]),
        ):
            np.testing.assert_array_equal(np.flatnonzero(mask[arm, env, batch]), want)

    def test_random_controls_share_the_order(self):
        data = _public()
        data["current"][1, ..., 1] ^= 1
        data["current"][1, 0, ::2, 0] ^= 1
        mask = verify_masks(data)
        draws = np.random.default_rng(867403).random((2, 512, 8))
        cutoff = np.sort(draws, axis=-1)[..., 1, None]
        np.testing.assert_array_equal(mask[3], draws <= cutoff)
        np.testing.assert_array_equal(mask[4, 0], mask[3, 0])
        self.assertFalse(mask[4, 1, 1:].any())
        selected = np.flatnonzero(mask[4, 1, 0])
        want = 2 * np.argsort(draws[1, 0, ::2])[:2]
        np.testing.assert_array_equal(selected, np.sort(want))

    def test_invalid_public(self):
        data = _public()
        for k in data:
            with self.assertRaises(ValueError):
                verify_masks({**data, k: data[k] + 2})
            with self.assertRaises(ValueError):
                verify_masks({**data, k: data[k][0]})
        with self.assertRaises(ValueError):
            verify_masks({**data, "repairs": data["repairs"].astype(float)})


class TestConditional(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(471)
        grid = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        self.flags = np.stack([rng.permutation(grid) for _ in range(32)])
        self.prior = rng.integers(2, size=(256, 32, 2))
        self.target = rng.integers(8, size=(256, 32, 4))
        self.pred = np.broadcast_to(self.target, (2, 3, 14, 256, 32, 4)).copy()

    def test_disjoint_strata_and_seed_pooling(self):
        prior = np.prod(1 - 2 * self.prior, axis=-1)
        current = np.prod(1 - 2 * self.flags, axis=-1)
        equal = prior[..., None] == current
        bad = (self.target + 3) % 8
        self.pred[0, :, 2] = np.where(equal, self.target, bad)
        self.pred[1, :2, 13] = np.where(equal, bad, self.target)
        want = np.ones((2, 2, 14))
        want[0, 1, 2] = 0.0
        want[1, 0, 13] = 1 / 3
        np.testing.assert_array_equal(
            blind(self.pred, self.target, self.flags, self.prior), want
        )

    def test_require_balance_within_each_pair(self):
        # Preserve overall balance while removing it from individual accounts.
        self.flags[0] = [0, 0]
        self.flags[1] = [0, 1]
        self.prior[:, :2] = 0
        with self.assertRaisesRegex(ValueError, "per notice and account"):
            blind(self.pred, self.target, self.flags, self.prior)
