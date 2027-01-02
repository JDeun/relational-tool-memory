import unittest

import numpy as np
import rtm_repair_memodayproofbudget_fit as fit
import rtm_repair_memodayproofbudget_policy as policy
import rtm_repair_memodayproofbudget_score as score
import rtm_repair_memodayproofbudget_verify as verify


class ProofBudgetTest(unittest.TestCase):
    def test_constant(self):
        ids = np.array([0, 1, 1, -1])
        x = np.ones((4, 5))
        model = fit.fit({"ids": ids, "features": x, "wrong": np.array([0, 1, 1, 1])})
        np.testing.assert_allclose(fit.risk(model, ids, x), [2 / 3, 2 / 3, 2 / 3, 0])

    def test_group_and_budget(self):
        ids = np.full((4, 64, 4), -1)
        ids[:, 0] = [0, 2, 2, 2]
        ids[:, 2:28, 0] = np.arange(2, 28)
        risk = np.zeros_like(ids, float)
        risk[:, 0, 1:] = 1.0
        x = np.zeros((*ids.shape, 5))
        tie = np.random.default_rng(907001).random((3, 64, 128))[[0, 1, 2, 0]]
        q, blocked = policy.check_links(ids, x, risk, tie)
        material = {
            "queries": q,
            "blocked": blocked,
            "features": x,
            "risk": risk,
            "ids": ids,
            "tie": tie,
        }
        np.testing.assert_array_equal(verify._retractions(ids, material), blocked)
        np.testing.assert_array_equal(blocked[0, 0, 0], [False, True, True, True])
        self.assertTrue((q[:, :4, :, 0] >= 0).all())
        self.assertTrue((q[:, 4] == -1).all())
        self.assertFalse(blocked[:, 4].any())
        q[0, 0, 0, 2] = 1
        with self.assertRaises(AssertionError):
            verify._retractions(ids, material)

    def test_never_reject_unused(self):
        ids = np.full((4, 64, 4), -1)
        x = {"ids": ids, "blocked": np.ones((4, 5, 64, 4), bool)}
        with self.assertRaises(ValueError):
            score.grade(x, {}, None)
