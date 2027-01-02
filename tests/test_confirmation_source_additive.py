import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_additive as m


class AdditiveSource(unittest.TestCase):
    def test_each_rotation_uses_only_stable_single_events(self):
        rng = np.random.default_rng(5616)
        x = rng.normal(size=(3, len(m.source.KEYS), 7))
        z = m.additive(x)
        for i, (_, n, k) in enumerate(m.source.KEYS):
            expected = k * x[:, m.ANCHORS[0]] + (n - k) * x[:, m.ANCHORS[1]]
            np.testing.assert_allclose(z[:, i], expected, rtol=1e-12, atol=1e-12)
        x[:, (m.base.D == 1) | (m.base.N != 1)] = np.nan
        np.testing.assert_array_equal(z, m.additive(x))
        np.testing.assert_array_equal(z[:, m.base.N == 0], 0)
        x[0, m.ANCHORS[0], 0] = np.nan
        with self.assertRaises(ValueError):
            m.additive(x)

    def test_count_coordinates_and_shared_inverse(self):
        x = np.tile(m.COUNTS[None] / 16, (3, 1, 1))
        np.testing.assert_array_equal(m.additive(x), x)
        check = m.span(x)
        for row in [*check["rotations"], check["shared"]]:
            self.assertEqual(row["rank"], 2)
            self.assertLess(row["countError"], 1e-12)
            self.assertLess(row["logOddsError"], 1e-12)
        # Rotation-specific inverses need not correspond to one shared decoder.
        x[2] = -x[2]
        check = m.span(x)
        self.assertLess(max(a["countError"] for a in check["rotations"]), 1e-12)
        self.assertGreater(check["shared"]["countError"], 1)

    def test_relative_rank_and_degenerate_basis(self):
        x = np.zeros((3, len(m.source.KEYS), 2))
        x[0, m.ANCHORS] = np.diag([1, 1e-11])
        x[1, m.ANCHORS] = np.diag([1e-11, 1e-19])
        check = m.span(m.additive(x))
        self.assertEqual([r["rank"] for r in check["rotations"]], [1, 2, 0])
        self.assertEqual(check["shared"]["rank"], 1)

    def test_direct_replay_checks_predictions_and_rates(self):
        a = np.full((len(m.s.NAMES), 5, 3, len(m.source.KEYS)), 0.7)
        old = a[m.sample.INDEX].copy()
        a[0, 0, 1, 0] = 0.75
        p = m.s.forecast(a)
        err, gap = m.compare(a, p, old)
        self.assertEqual(max(err.values()), 0.0)
        self.assertAlmostEqual(gap[0], 0.05)
        self.assertGreater(gap[1], 0)
        p[m.sample.INDEX, 1, 0, 2, 1, 2] += 1e-6
        with self.assertRaises(ArithmeticError):
            m.compare(a, p, old)
        with self.assertRaises(ArithmeticError):
            m.compare(a, m.s.forecast(a), old + 1e-6)

    def test_paired_summary_and_flags(self):
        scores = np.zeros((64, 4, len(m.s.NAMES), len(m.sample.FIELDS)))
        scores[4:, 1, 0, 0] = 0.15
        scores[4:, 1, m.sample.INDEX, 0] = 0.14
        flags = np.zeros((64, len(m.sample.GATES)), bool)
        flags[4:, :3] = True
        gains = np.zeros_like(scores[..., 0])
        gains[4:, 1, 0] = 0.125
        gaps = np.tile([0.1, 0.2], (64, 1))
        doc = m.summarize(scores, flags, gains, gaps)
        self.assertTrue(doc["sampleReliable"])
        self.assertFalse(doc["pass"])
        self.assertAlmostEqual(doc["maxAbsBrierGap"][1], 0.01)
        self.assertEqual(doc["maxAbsPredictionGap"], 0.2)
        self.assertEqual(doc["pairedGain"]["mean"][1][0], 0.125 * 60 / 64)
        self.assertEqual(doc["gainWins"][1][0], 60)


if __name__ == "__main__":
    unittest.main()
