"""Synthetic checks of the top-two diagnostic, with no captured observations."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memopair_direct import NAMES, direct
from rtm_repair_memopairtop_policy import collect, predict

RULES = np.array(
    [
        list(map(int, s))
        for s in (
            "11110000",
            "00001111",
            "11001100",
            "00110011",
            "10101010",
            "01010101",
            "01100110",
            "10011001",
        )
    ]
)


class PairTopPolicy(unittest.TestCase):
    def test_first_separating_state_and_noisy_reports(self):
        counts = np.array([[30, 4, 24, 5, 5, 4, 4, 4], [73, 1, 1, 1, 1, 1, 1, 1]])
        observed = np.stack([RULES.repeat(c, axis=0) for c in counts])
        out = predict(np.zeros((2, 80)), observed, np.array([0, 0]))
        np.testing.assert_allclose(out["mass"], counts / 80)
        np.testing.assert_array_equal(out["choice"], [2, 0])
        np.testing.assert_array_equal(out["best"], [[2, 0], [1, 0]])
        np.testing.assert_array_equal(out["noisy"][0], [[3, 0], [2, 0]])
        # A sufficiently strong prior can outweigh a noisy contradictory reply.
        np.testing.assert_array_equal(out["noisy"][1], 0)

    def test_ties_split_record_weight_and_favor_low_indices(self):
        sim = np.linspace(-1, 1, 80)[None]
        out = predict(sim, np.zeros((1, 80, 8), int), np.array([7]))
        np.testing.assert_allclose(out["mass"], 1 / 8)
        np.testing.assert_array_equal(out["choice"], [0])
        np.testing.assert_array_equal(out["best"], [[1, 0]])
        np.testing.assert_array_equal(out["noisy"], [[[0, 1], [1, 0]]])

    def test_bound_and_reference_reader(self):
        rng = np.random.default_rng(244)
        n = 11
        sim = rng.uniform(-0.5, 0.5, (n, 80))
        observed = rng.integers(2, size=(n, 80, 8))
        old = rng.integers(8, size=n)
        out = predict(sim, observed, old)
        for row in range(n):
            support = np.zeros(8)
            for cosine, record in zip(sim[row], observed[row], strict=True):
                errors = np.count_nonzero(record != RULES, axis=1)
                tied = errors == errors.min()
                support[tied] += np.exp(16 * cosine) / tied.sum()
            mass = support / support.sum()
            np.testing.assert_allclose(out["mass"][row], mass, rtol=1e-12)
            chosen = out["choice"][row]
            values = [
                sum(mass[col == reply].max() for reply in (0, 1)) for col in RULES.T
            ]
            self.assertAlmostEqual(values[chosen], max(values))
            self.assertAlmostEqual(values[chosen], sum(sorted(mass)[-2:]))
            for j, state in enumerate((old[row], chosen)):
                for reply in (0, 1):
                    score = support * np.where(RULES[:, state] == reply, 9, 1)
                    self.assertEqual(out["noisy"][row, j, reply], score.argmax())
        actions = direct(
            sim, observed, out["choice"], old, np.tile(np.arange(8), (n, 1))
        )
        np.testing.assert_array_equal(
            RULES[out["best"]], actions[:, :, :, 0, NAMES.index("sum16")]
        )

    def test_collect_uses_isolated_damage_in_lexical_order(self):
        rng = np.random.default_rng(843)
        truth = RULES[np.arange(80) % 8]
        original = truth.copy()
        sim = rng.uniform(-0.3, 0.3, (3, 80))
        sim[1, :2] = 1
        choices = rng.integers(8, size=(28, 3))
        out = collect(sim, truth, choices)
        for k, pair in enumerate(combinations(range(8), 2)):
            obs = np.tile(original, (3, 1, 1))
            for j, top in enumerate(sim.argmax(axis=1)):
                for cell in pair:
                    obs[j, top, cell] ^= 1
            for key, expected in predict(sim, obs, choices[k]).items():
                np.testing.assert_array_equal(out[key][k], expected)
        np.testing.assert_array_equal(truth, original)

    def test_invalid_inputs(self):
        sim = np.zeros((1, 80))
        obs = np.zeros((1, 80, 8), int)
        for args in (
            (np.full_like(sim, np.nan), obs, [0]),
            (sim, obs[:, :-1], [0]),
            (sim, obs + 2, [0]),
            (sim, obs, [8]),
            (sim, obs, [-1]),
        ):
            with self.assertRaises(ValueError):
                predict(*args)
