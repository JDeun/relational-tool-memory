import unittest

import numpy as np
import rtm_repair_channelpilot_policy as src


class ChannelPilot(unittest.TestCase):
    def test_direction_and_cost(self):
        calls = []

        def call(*args):
            calls.append(args)
            return src.tools.call(*args)

        trace = src.force(call)
        self.assertEqual(len(calls), 32)
        np.testing.assert_array_equal(
            trace[:, :2] != trace[:, 2:], np.tile(np.eye(2, dtype=bool), (4, 1))
        )
        with self.assertRaises(ValueError):
            src.force(lambda *args: ("unchanged", "same"))

    def test_law(self):
        out = src.policies()
        np.testing.assert_allclose(
            out["mass"].sum(1)[0], out["mass"].sum(1)[1], atol=1e-15, rtol=0
        )
        np.testing.assert_allclose(out["pilot"].sum(1), 1)
        np.testing.assert_allclose(out["marker"][0], out["marker"][1])
        self.assertTrue(np.all(np.diff(out["posterior"][3:]) < 0))

    def test_no_lookahead(self):
        p = src.policies()
        for plan, mean in zip(p["sequence"], p["h"], strict=True):
            self.assertEqual(len(np.unique(plan[:, 0])), 1)
            for i, row in enumerate(src.OBS):
                seen = np.ones(18, bool)
                for t, j in enumerate(plan[i]):
                    self.assertTrue((plan[seen, t] == j).all())
                    if j < 0:
                        self.assertTrue((plan[i, t:] == -1).all())
                        break
                    self.assertNotIn(j, plan[i, :t])
                    seen &= src.OBS[:, j] == row[j]
                self.assertTrue((mean[seen] == mean[i]).all())

    def test_reject_bad_laws_and_abstain_at_high_fee(self):
        a, b = src.worlds()
        for x in (a * 2, a - b, a[:, :5], a * np.nan):
            with self.assertRaises(ValueError):
                src.solve(x)
        for x in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                src.counts(np.array([x]))
            with self.assertRaises(ValueError):
                src.solve(b, x)
        cost, plan, h = src.solve(a, fee=1)
        self.assertAlmostEqual(cost, 0.25)
        self.assertTrue((plan == -1).all())
        np.testing.assert_allclose(h, 0, atol=1e-14)
