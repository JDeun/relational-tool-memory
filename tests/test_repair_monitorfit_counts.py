"""R7332. Synthetic checks on calibration, peer mismatch, and slot alignment."""

import math
import unittest

import numpy as np
from rtm_repair_monitorfit_counts import reduce_votes


class MonitorFitCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7332)
        slot = np.repeat(np.arange(16), 8)
        self.slots = np.stack([rng.permutation(slot) for _ in range(8)])
        answers = rng.integers(2, size=(8, 128))
        self.sign = 1 - 2 * answers
        self.index = np.stack([self.slots // 2, self.slots % 2, answers], axis=-1)
        self.raw = np.zeros((8, 2, 4, 128, 85), np.int8)
        self.state = np.zeros((8, 17, 16, 4, 2, 2, 16, 8), np.int8)
        self.env = np.array([[0.70, 0.10], [0.85, 0.20], [0.25, 0.35]])

    def run_counts(self):
        return reduce_votes(self.index, self.raw, self.state, self.env)

    def test_unchanged_and_fixed_choices(self):
        self.state[..., :4] = np.arange(4)[:, None, None, None, None]
        self.state[..., 4:] = np.arange(4)
        self.raw[:, :, :, :, 0] = -self.sign[:, None, None]
        self.raw[:, :, 0, :, 0] = self.sign[:, None]
        result = self.run_counts()
        self.assertEqual(result["accuracy"].shape, (3, 8, 8, 2, 85))
        self.assertEqual(result["edit"].shape, (3, 8, 8))
        self.assertEqual(result["clean"].shape, (3, 8, 8))
        np.testing.assert_allclose(result["accuracy"][..., 1:], 0.5)
        for row, (p, _) in enumerate(self.env):
            for a in range(8):
                clean = p if a < 4 else float(a == 4)
                edit = 0 if a < 4 else 1 - (p if a == 4 else (1 - p) / 3)
                np.testing.assert_allclose(result["clean"][row, :, a], clean)
                np.testing.assert_allclose(result["edit"][row, :, a], edit)
                np.testing.assert_allclose(result["accuracy"][row, :, a, :, 0], clean)

    def test_same_peer_rate_different_trusted_counts(self):
        self.state.fill(1)
        self.state[:, :, 4, :, :, :, :, 0] = 0
        self.state[:, 0, :, :, :, :, :, 1] = 0
        clean = self.run_counts()["clean"]
        # Both environments have disagreement probability .26 among peers.
        np.testing.assert_allclose(clean[0, :, 0], clean[1, :, 0])
        np.testing.assert_allclose(clean[0, :, 1], 0.9**16)
        np.testing.assert_allclose(clean[1, :, 1], 0.8**16)

    def test_joint_branch_with_role_and_error(self):
        self.state.fill(1)
        for a in range(8):
            self.state[:, 2 * a + 2, 15 - 2 * a, a % 4, a // 4, a % 2, :, a] = 0
        clean = self.run_counts()["clean"]
        for row, (p, error) in enumerate(self.env):
            rate = error + (1 - 2 * error) * 2 * (1 - p) / 3
            for a in range(8):
                c, k = 2 * a + 2, 15 - 2 * a
                cal = math.comb(16, c) * error**c * (1 - error) ** (16 - c)
                peer = math.comb(15, k) * rate**k * (1 - rate) ** (15 - k)
                init = p if a % 4 == 0 else (1 - p) / 3
                check = error if a % 2 else 1 - error
                expected = cal * peer * init * 0.5 * check
                np.testing.assert_allclose(clean[row, :, a], expected, rtol=1e-12)

    def test_shuffled_slots_and_models(self):
        final = (np.arange(8)[:, None] + np.arange(16)) % 4
        self.state[:] = final[:, None, None, None, None, None, :, None]
        expected = np.take_along_axis(final, self.slots, axis=1)
        match = np.arange(4)[:, None] == expected[:, None]
        self.raw[:, 0, :, :, 84] = np.where(match, 1, -1) * self.sign[:, None]
        self.raw[:, 1] = -self.raw[:, 0]
        result = self.run_counts()
        np.testing.assert_allclose(result["accuracy"][..., 0, 84], 1)
        np.testing.assert_allclose(result["accuracy"][..., 1, 84], 0)
        np.testing.assert_allclose(result["clean"], 0.25)
        np.testing.assert_allclose(result["edit"], 0.75)

    def test_invalid_environments_and_shapes(self):
        for env in ([], [[0.5]], [[0.9, 0]], [[1, 0.2]], [[0.6, 0.5]], [[np.nan, 0.1]]):
            with self.assertRaises(ValueError):
                reduce_votes(self.index, self.raw, self.state, env)
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.state[:, :-1], self.env)
        self.state.flat[0] = 4
        with self.assertRaises(ValueError):
            self.run_counts()
        self.state.flat[0] = 0
        self.index[0, 0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.run_counts()
