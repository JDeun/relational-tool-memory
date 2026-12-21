"""R7335. Synthetic paired observations with closed-form histogram probabilities."""

import math
import unittest

import numpy as np
from rtm_repair_twinprobe_counts import reduce_votes


def _closed_form(p, e):
    # Decompose the prior into equal mass on all codes and excess on clean.
    q = (1 - p) / 3
    x = q + (p - q) * (1 - e) ** 2
    z = q + (p - q) * e**2
    y = 1 - x - z
    law = [
        math.comb(15, a) * math.comb(15 - a, b) * x**a * y**b * z ** (15 - a - b)
        for a in range(16)
        for b in range(16 - a)
    ]
    return [x, y, z], law


class TwinProbeCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7335)
        slot = np.repeat(np.arange(16), 8)
        self.slots = np.stack([rng.permutation(slot) for _ in range(8)])
        answers = rng.integers(2, size=(8, 128))
        self.sign = 1 - 2 * answers
        self.index = np.stack([self.slots // 2, self.slots % 2, answers], axis=-1)
        self.raw = np.zeros((8, 2, 4, 128, 85), np.int8)
        self.state = np.zeros((8, 136, 4, 2, 2, 16, 5), np.int8)
        self.env = np.array([[0.70, 0.10], [0.85, 0.20], [0.25, 0.35]])

    def run_counts(self):
        return reduce_votes(self.index, self.raw, self.state, self.env)

    def test_full_histogram_and_same_single_probe_marginal(self):
        result = self.run_counts()
        self.assertEqual(result["rates"].shape, (3, 3))
        self.assertEqual(result["law"].shape, (3, 136))
        for row, (p, e) in enumerate(self.env):
            rates, law = _closed_form(p, e)
            np.testing.assert_allclose(result["rates"][row], rates, rtol=1e-12)
            np.testing.assert_allclose(result["law"][row], law, rtol=1e-12)
            self.assertAlmostEqual(result["law"][row].sum(), 1)
        np.testing.assert_allclose(result["rates"][:2] @ [0, 0.5, 1], 0.26)
        self.assertFalse(np.allclose(result["law"][0], result["law"][1]))
        np.testing.assert_allclose(result["rates"][2], [0.25, 0.5, 0.25])

    def test_identity_and_fixed_choices(self):
        self.state[..., :4] = np.arange(4)
        self.state[..., 4] = np.arange(4)[:, None, None, None]
        self.raw[:, :, :, :, 0] = -self.sign[:, None, None]
        self.raw[:, :, 0, :, 0] = self.sign[:, None]
        result = self.run_counts()
        self.assertEqual(result["accuracy"].shape, (3, 8, 5, 2, 85))
        self.assertEqual(result["edit"].shape, (3, 8, 5))
        self.assertEqual(result["clean"].shape, (3, 8, 5))
        np.testing.assert_allclose(result["accuracy"][..., 1:], 0.5)
        for row, (p, _) in enumerate(self.env):
            for a in range(5):
                clean = p if a == 4 else float(a == 0)
                edit = 0 if a == 4 else 1 - (p if a == 0 else (1 - p) / 3)
                np.testing.assert_allclose(result["clean"][row, :, a], clean)
                np.testing.assert_allclose(result["edit"][row, :, a], edit)
                np.testing.assert_allclose(result["accuracy"][row, :, a, :, 0], clean)

    def test_joint_histogram_and_probe_errors(self):
        self.state.fill(1)
        selected = (0, 39, 71, 120, 135)
        for a, h in enumerate(selected):
            self.state[:, h, a % 4, a // 2 % 2, a % 2, :, a] = 0
        clean = self.run_counts()["clean"]
        for row, (p, e) in enumerate(self.env):
            _, law = _closed_form(p, e)
            for a, h in enumerate(selected):
                init = p if a % 4 == 0 else (1 - p) / 3
                errors = (a % 4).bit_count()
                expected = law[h] * init * e**errors * (1 - e) ** (2 - errors)
                np.testing.assert_allclose(clean[row, :, a], expected, rtol=1e-12)

    def test_shuffled_slots_and_models(self):
        final = (np.arange(8)[:, None] + np.arange(16)) % 4
        self.state[:] = final[:, None, None, None, None, :, None]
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
