import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_evidence as ev


class TestVerification(unittest.TestCase):
    def test_marginals(self):
        for m in ev.EXTRA:
            j = ev.populations(9, m).reshape(2, 10, 9, 5 + m, 2)
            self.assertEqual(j.shape[3], 5 + m)
            np.testing.assert_allclose(j.sum((1, 2, 3)), 0.5)
            np.testing.assert_allclose(j[0], j[1, :, ::-1], atol=1e-15, rtol=0)
            np.testing.assert_allclose(
                j.sum(3), ev.populations(9, 0).reshape(2, 10, 9, 5, 2).sum(3)
            )

    def test_break_even(self):
        lower = np.full((5, 101), 0.3)
        lower[1] = 0.29
        doc, raw = ev.decide(
            np.stack((lower, lower), -1), lower, np.array([0.295, 0.295, 0.295])
        )
        self.assertEqual(doc["reject"], [True, False, False, False])
        self.assertEqual(doc["witnesses"][0]["bestBalanced"], 0)
        self.assertEqual(doc["witnesses"][1]["bestBalanced"], 1)
        np.testing.assert_allclose(raw["paid"][1, 1], 0.29375)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ev.populations(9, 3)
