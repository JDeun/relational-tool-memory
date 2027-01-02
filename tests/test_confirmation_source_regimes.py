import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_regimes as study


class RegimeTest(unittest.TestCase):
    def setUp(self):
        self.panel = np.full((3, 2, 4, 4, len(study.ARMS), 3), 0.25)
        self.panel[:, 1, :, :, 0, :2] = 0.245

    def test_harm_independent_of_mean(self):
        d, _ = study.summarize(self.panel)
        self.assertTrue(d["unique"])
        self.panel[2, 1, 3, 2, 0, 1] = 0.2511
        d, _ = study.summarize(self.panel)
        self.assertEqual(d["counts"], [3, 2, 2, 2])
        self.assertEqual(d["lostCells"][2][0], 1)
        self.assertFalse(d["transfer"])

    def test_require_both_references_cost_and_controls(self):
        self.panel[1, 0, :, :, 0, 0] = 0.245001
        self.panel[0, 1, :, :, study.ARMS.index("broad"), 1] = 0.245
        d, _ = study.summarize(self.panel)
        self.assertEqual(d["counts"], [2, 3, 2, 1])
        self.assertEqual(d["winCounts"][-1], 2)

    def test_laws(self):
        q = study.rates(np.array([0.2, 0.3]))
        np.testing.assert_allclose(q[3], [0.225, 0.275])
        law = study.make_laws(q)
        np.testing.assert_allclose(law.sum((2, 3, 4)), 1.0, atol=1e-13)
        np.testing.assert_allclose(law.sum((2, 3)), 0.5, atol=1e-13)
        with self.assertRaises(ValueError):
            study.score_seed(law, np.zeros((2, 4, 12, 2673)), q[0], q, 0.0015)
