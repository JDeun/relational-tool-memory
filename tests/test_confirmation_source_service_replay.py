import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_replay as m


class TestCenteredReplay(unittest.TestCase):
    def test_every_comparison_required(self):
        diff = np.full((2, 3, len(m.ARMS) - 1), m.score.MARGIN)
        ci = np.stack([diff / 2, diff * 2], -1)
        self.assertFalse(m.requirements(diff, ci, False)[1].any())
        self.assertTrue(m.requirements(diff, ci, True)[1].all())
        for arm in m.REQUIRED:
            test = ci.copy()
            test[1, 2, m.ARMS.index(arm) - 1, 0] = 0
            cells = m.requirements(diff, test, True)[1]
            self.assertEqual(cells.sum(), 5)
            self.assertFalse(cells[1, 2])

    def test_constant_raw_forecasts_reduce_to_class_prior(self):
        n = 18
        prior = np.array([0.2, 0.3, 0.5])
        p = np.broadcast_to(prior, (n, 2, 3, len(m.score.ARMS), 3)).copy()
        v = {
            "start": np.arange(n) * 4,
            "duration": np.ones(n, int),
            "ids": np.arange(n) + 1,
            "pr": np.ones(n, bool),
            "y": np.arange(n) % 3,
            "probs": p,
        }
        doc, raw = m.evaluate(v, prior)
        self.assertFalse(doc["passAll"])
        self.assertEqual(doc["counts"], [n, n, 0, n])
        np.testing.assert_allclose(raw["difference"][..., :-1], 0, rtol=0, atol=1e-13)
        raw["adjusted"][0, 0, 0, 0, 0] += 0.1
        with self.assertRaises(AssertionError):
            m.audit(v, prior, raw)
