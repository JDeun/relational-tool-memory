import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_score as probe
import rtm_carry_online_budget_confirmation_source_switch_frontier as m


class SwitchFrontier(unittest.TestCase):
    def test_population_moments_and_continuous_optimum(self):
        law = np.broadcast_to(np.array([0.6, 0.4]) / 3, (1, 3, 2))
        candidates = np.array([[0.75], [0.25], [0.0], [0.3]])
        panel, stats = m.evaluate(law, [0.25], candidates, [0.1, 0.8], [0.1, 0.8], 0.2)
        self.assertEqual(m.FIELDS, ("A", "B", "optimum", "saving"))
        np.testing.assert_array_equal(m.GRID, np.arange(17) / 16)
        self.assertEqual(panel.shape, (4, 17, 3))
        self.assertEqual(stats.shape, (4, 4))
        np.testing.assert_allclose(
            stats,
            [
                [0.25, 0.075, 0.3, 0.0225],
                [0, 0, 0, 0],
                [0.0625, -0.0375, 0, 0],
                [0.0025, 0.0075, 1, 0.0125],
            ],
            rtol=0,
            atol=1e-15,
        )
        self.assertGreater(panel[0, :, 0].min(), panel[0, 0, 0] - stats[0, 3])
        np.testing.assert_array_equal(panel[1], np.tile(panel[1, 0], (17, 1)))

    def test_panel_matches_direct_policy_for_every_strength(self):
        rng = np.random.default_rng(5648)
        law = rng.random((21, 3, 2))
        law[-1] = 0
        law /= law.sum()
        recent = rng.random(21)
        candidates = rng.random((3, 21))
        candidates[2, :-1] = recent[:-1]
        args = [0.2, 0.35], [0.4, 0.15], 0.0015
        panel, stats = m.evaluate(law, recent, candidates, *args)
        np.testing.assert_array_equal(stats[2], 0)
        for i, candidate in enumerate(candidates):
            for j, strength in enumerate(m.GRID):
                current = (1 - strength) * recent + strength * candidate
                expected = probe.evaluate(law, current, *args, 1.0)
                np.testing.assert_allclose(panel[i, j], expected, rtol=0, atol=1e-14)
            forecast = (1 - stats[i, 2]) * recent + stats[i, 2] * candidate
            brier = probe.evaluate(law, forecast, *args, 1.0)[0]
            self.assertAlmostEqual(panel[i, 0, 0] - brier, stats[i, 3])

    def test_preserve_endpoint_and_strict_probe_tie(self):
        law = np.full((1, 3, 2), 1 / 6)
        rates = [0.25, 0.75]
        # 1 + (1e-20 - 1) rounds to zero. A positive forecast warrants a free probe.
        panel, _ = m.evaluate(law, [1], [[1e-20]], rates, rates, 0)
        self.assertEqual(panel[0, 0, 2], 0)
        self.assertAlmostEqual(panel[0, -1, 2], 1)
        panel, _ = m.evaluate(law, [0], [[1]], rates, rates, 0.0625)
        self.assertEqual(panel[0, 8, 2], 0)
        self.assertAlmostEqual(panel[0, 8, 1], 0.25)

    def test_invalid_inputs(self):
        law = np.full((1, 3, 2), 1 / 6)
        args = [law, [0.5], [[0.2]], [0.2, 0.4], [0.1, 0.3], 0.0015]
        for index, bad in (
            (0, law * 2),
            (0, np.full((1, 5, 2), 0.1)),
            (1, [np.nan]),
            (1, [0.1, 0.3]),
            (2, []),
            (2, [0.5]),
            (2, [[0.2, 0.3]]),
            (2, [[1.1]]),
            (2, [[np.nan]]),
            (3, [0.1, 1]),
            (4, [np.nan, 0.2]),
            (5, -1),
        ):
            trial = args.copy()
            trial[index] = bad
            with self.subTest(index=index), self.assertRaises(ValueError):
                m.evaluate(*trial)


if __name__ == "__main__":
    unittest.main()
