import unittest

import numpy as np
import rtm_carry_online_budget_stream_interval_fit as m


class IntervalFitTests(unittest.TestCase):
    def test_merge_and_reverse(self):
        rng = np.random.default_rng(84)
        rows = rng.normal(size=(4, 2, 149))
        tables = rng.random((2, 7, 2, 25))
        actual = m.predictions(rows, tables)
        np.testing.assert_allclose(actual, m.predictions(rows[:, ::-1], tables[::-1]))
        same = m.predictions(rows, np.stack([tables[0], tables[0]]))
        np.testing.assert_allclose(
            same,
            rows.sum(1) @ np.stack([m.base.solver.features(t) for t in tables[0]]).T,
        )
        with self.assertRaises(ValueError):
            m.predictions(rows[:, 0], tables)

    def test_rows(self):
        d = {"terms": np.zeros((2, 4, 2, 74)), "scores": np.zeros((2, 4, 5))}
        d["scores"][0, 3, 0] = 0.8
        d["terms"][1, 3, 1, 73] = 0.2
        rows = m.training_rows(d, 3)
        self.assertEqual(rows.shape, (2, 149))
        self.assertEqual(rows[0, 0], 0.8)
        self.assertEqual(rows[1, -1], 0.2)

    def test_missing_range(self):
        x = np.zeros((4, 2, 2, 2, 6, 2, 149))
        x[..., 0, 1] = 1.0
        x[..., 0, 2] = 1.0
        counts = np.full((4, 2, 6), 8192.0)
        priors = np.zeros((4, 7, 2, 25))
        d = m.fit(x, counts, priors)
        self.assertEqual(np.array(d["point"]).shape, (2, 2, 25))
        self.assertTrue(np.isfinite(d["held"]).all())
        self.assertAlmostEqual(d["means"][0][0], 0.25 / 8192)
