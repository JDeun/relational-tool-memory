"""R7329. Synthetic checks for per-operation peer inspection scores."""

import math
import unittest

import numpy as np
from rtm_repair_originprobe_counts import reduce_votes


class OriginProbeCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7329)
        self.slot = rng.permutation(np.repeat(np.arange(16), 8))
        answer = rng.integers(2, size=128)
        self.index = np.column_stack((self.slot // 2, self.slot % 2, answer))
        self.sign = 1 - 2 * answer
        self.raw = np.zeros((4, 128, 250), np.int8)
        self.state = np.zeros((16, 4, 2, 2, 16, 8), np.int8)

    def test_identity_and_fixed_receipts(self):
        self.state[..., :4] = np.arange(4)[:, None, None, None, None]
        self.state[..., 4:] = np.arange(4)
        self.raw[:, :, 0] = -self.sign
        self.raw[0, :, 0] = self.sign
        result = reduce_votes(self.index, self.raw, self.state)
        self.assertEqual(result["groups"].shape, (4, 8, 8, 250))
        self.assertEqual(result["clean"].shape, (4, 8))
        self.assertEqual(result["edit"].shape, (4, 8))
        np.testing.assert_allclose(result["groups"][..., 1:], 0.5)
        for e, p in enumerate((0.25, 0.5, 0.7, 0.95)):
            for a in range(8):
                clean = p if a < 4 else float(a == 4)
                edit = 0 if a < 4 else 1 - (p if a == 4 else (1 - p) / 3)
                self.assertAlmostEqual(result["clean"][e, a], clean)
                self.assertAlmostEqual(result["edit"][e, a], edit)
                np.testing.assert_allclose(result["groups"][e, :, a, 0], clean)

    def test_shuffled_tickets_paired_languages_and_method_order(self):
        # Each strategy repairs exactly one operation in both languages
        # and the following operation in only one language.
        self.state.fill(3)
        for a in range(8):
            self.state[..., 2 * a : 2 * a + 2, a] = 0
            self.state[..., 2 * ((a + 1) % 8), a] = 0
        self.raw[0, :, 3] = self.sign
        self.raw[3, :, 3] = -self.sign
        self.raw[..., 249] = -self.raw[..., 3]
        self.raw[0, :, 6] = self.sign
        self.raw[3, :, 6] = -self.sign
        self.raw[:, self.slot % 2 == 1, 6] = 0
        groups = reduce_votes(self.index, self.raw, self.state)["groups"]
        expected = np.eye(8) + 0.5 * np.roll(np.eye(8), 1, axis=0)
        for env in groups:
            np.testing.assert_allclose(env[..., 3], expected)
            np.testing.assert_allclose(env[..., 249], 1 - expected)
            np.testing.assert_allclose(env[..., 6], 0.25 + 0.5 * (expected > 0))

    def test_count_probability_and_first_probe_error(self):
        self.state.fill(1)
        for a in range(8):
            self.state[2 * a + 1, :, 1, a % 2, :, a] = 0
        clean = reduce_votes(self.index, self.raw, self.state)["clean"]
        for e, q in enumerate((0.5, 0.4, 0.32, 0.22)):
            for a in range(8):
                k = 2 * a + 1
                prob = math.comb(15, k) * q**k * (1 - q) ** (15 - k)
                np.testing.assert_allclose(clean[e, a], prob * (0.1 if a % 2 else 0.4))

    def test_bad_shapes_and_codes(self):
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.state[:-1])
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw[..., :-1], self.state)
        self.state.flat[0] = 4
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.state)
        self.state.flat[0] = 0
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.state)
