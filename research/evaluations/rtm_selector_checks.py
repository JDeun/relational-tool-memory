"""Verify that candidate ranking cannot learn from outcomes of its own held-out group."""

import unittest

import numpy as np
import rtm_internal_selector as model
import torch


class SelectorChecks(unittest.TestCase):
    def test_gains_match_explicit_replies(self):
        rng = torch.Generator().manual_seed(78201)
        for _ in range(16):
            table = torch.rand(3, 16, dtype=torch.float64, generator=rng)
            table /= table.sum()
            direct, cause = model.probe.gains(table)
            joint = model.distributions(table)
            for i, panel in enumerate(joint):
                prob = panel.sum((0, 2))
                conditional = panel.sum(2) / prob
                score = (((conditional - table.sum(1)[:, None]) ** 2) * prob).sum()
                self.assertAlmostEqual(float(score), float(cause[i]), places=11)
                self.assertAlmostEqual(
                    model.profile.noise.value(table.sum(0), i + 1, 0.01), float(direct[i]), places=11
                )

    def test_group_and_candidate_isolation(self):
        rng = np.random.default_rng(78301)
        x = rng.normal(size=(256, 3, 16))
        gain = rng.normal(size=(256, 3))
        outcome = rng.normal(size=(256, 3))
        ctx = np.arange(256) % 4
        held = np.arange(256) // 8 % 8 == 0
        first, off = model.train(x, ctx, gain, outcome)
        np.testing.assert_array_equal(off, gain)
        outcome[held] *= -100
        replay, _ = model.train(x, ctx, gain, outcome)
        np.testing.assert_array_equal(replay[held], first[held])
        x[0] *= 100
        shift, _ = model.train(x, ctx, gain, outcome)
        held[0] = False
        np.testing.assert_array_equal(shift[held], first[held])

    def test_removed_group_cannot_change_remaining_ranking(self):
        rng = np.random.default_rng(78401)
        x = rng.normal(size=(256, 3, 16))
        value = rng.random((256, 3))
        actual = rng.random((256, 3))
        ctx = np.arange(256) % 4
        groups = np.arange(256) // 8 % 8
        a, _ = model.train(x, ctx, value, actual, skip=2)
        x[groups == 2] *= 100
        actual[groups == 2] *= -100
        z, _ = model.train(x, ctx, value, actual, skip=2)
        np.testing.assert_array_equal(a[groups != 2], z[groups != 2])

    def test_tie_order(self):
        self.assertEqual(model.select(np.array([[1, 1, 1], [1, 1, 0]]), [2, 2]).tolist(), [2, 0])


if __name__ == "__main__":
    unittest.main()
