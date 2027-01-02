"""R7323. Closed-form checks on synthetic votes and slot transitions."""

import math
import unittest

import numpy as np
from rtm_repair_peercheck_counts import reduce_votes


class PeerCheckCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7323)
        slot = np.repeat(np.arange(16), 8)
        self.slot = np.stack([rng.permutation(slot) for _ in range(7)])
        answer = rng.integers(2, size=(7, 128))
        self.index = np.stack((self.slot // 2, self.slot % 2, answer), -1)
        self.sign = 1 - 2 * answer
        self.raw = np.zeros((7, 2, 4, 128, 85), np.int8)
        self.state = np.zeros((7, 16, 4, 2, 2, 16, 8), np.int8)

    def test_prior_and_constant_strategies(self):
        self.state[..., :4] = np.arange(4)[:, None, None, None, None]
        self.state[..., 4:] = np.arange(4)
        self.raw[:, :, :, :, 0] = -self.sign[:, None, None]
        self.raw[:, :, 0, :, 0] = self.sign[:, None]
        result = reduce_votes(self.index, self.raw, self.state)
        self.assertEqual(result["accuracy"].shape, (4, 7, 8, 2, 85))
        self.assertEqual(result["clean"].shape, (4, 7, 8))
        self.assertEqual(result["edit"].shape, (4, 7, 8))
        np.testing.assert_allclose(result["accuracy"][..., 1:], 0.5)
        for e, p in enumerate((0.25, 0.50, 0.70, 0.95)):
            for a in range(8):
                clean = p if a < 4 else float(a == 4)
                edit = 0 if a < 4 else 1 - (p if a == 4 else (1 - p) / 3)
                np.testing.assert_allclose(result["clean"][e, :, a], clean)
                np.testing.assert_allclose(result["edit"][e, :, a], edit)
                np.testing.assert_allclose(result["accuracy"][e, :, a, :, 0], clean)

    def test_fifteen_peers_and_joint_probe_branch(self):
        self.state.fill(1)
        for a in range(8):
            self.state[:, 2 * a + 1, :, 1, a % 2, :, a] = 0
        clean = reduce_votes(self.index, self.raw, self.state)["clean"]
        for e, q in enumerate((0.5, 0.4, 0.32, 0.22)):
            for a in range(8):
                k = 2 * a + 1
                prob = math.comb(15, k) * q**k * (1 - q) ** (15 - k)
                np.testing.assert_allclose(
                    clean[e, :, a], prob * (0.1 if a % 2 else 0.4)
                )

    def test_shuffled_slots_and_model_order(self):
        final = (np.arange(7)[:, None] + np.arange(16)) % 4
        self.state[:] = final[:, None, None, None, None, :, None]
        expected = np.take_along_axis(final, self.slot, axis=1)
        match = np.arange(4)[:, None] == expected[:, None]
        self.raw[:, 0, :, :, 84] = np.where(match, 1, -1) * self.sign[:, None]
        self.raw[:, 1] = -self.raw[:, 0]
        result = reduce_votes(self.index, self.raw, self.state)
        np.testing.assert_allclose(result["accuracy"][..., 0, 84], 1)
        np.testing.assert_allclose(result["accuracy"][..., 1, 84], 0)
        np.testing.assert_allclose(result["clean"], 0.25)
        np.testing.assert_allclose(result["edit"], 0.75)

    def test_bad_shapes_and_codes(self):
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.state[:, :-1])
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw[..., :-1], self.state)
        self.state.flat[0] = 4
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.state)
        self.state.flat[0] = 0
        self.index[0, 0, 1] ^= 1
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.state)
