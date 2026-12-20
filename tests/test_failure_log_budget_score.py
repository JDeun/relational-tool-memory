"""Check scoped acceptance gates and the small-problem risk identity."""

import unittest

import numpy as np
import rtm_failure_log_budget_score as s


class BudgetScore(unittest.TestCase):
    def test_controls_on_each_side(self):
        x = np.full((2, 38, 8192), 0.07)
        x[:, s.SINGLE] = 0.075
        x[0, 0] = 0.0711
        x[1, 0] = 0.0709
        cells = np.arange(8192) % 4
        result = s.analyze(x, cells)
        np.testing.assert_array_equal(result["passed"], [False, True])
        np.testing.assert_array_equal(result["architecture"], [False, False])
        x[:, 0] = 0.069
        for j in range(1, 38):
            x[0, j] = 0.068
            np.testing.assert_array_equal(
                s.analyze(x, cells)["architecture"], [False, True]
            )
            x[0, j] = 0.07

    def test_enumerated_null(self):
        data = s.task.enumerate_null()
        np.testing.assert_allclose(data["mass"], np.ones(64), rtol=0, atol=1e-12)
        np.testing.assert_allclose(data["meanLimit"], 0.0008, rtol=0, atol=1e-12)
        self.assertTrue((data["estimatedHarm"] <= 0.0008 + 1e-12).all())

    def test_no_partial_reveal(self):
        prior = np.tile([0.2, 0.6, 0.2], (4, 8, 1))
        c = {"mixed": prior, "yes": prior[..., ::-1].copy(), "no": prior.copy()}
        c["yes"][:] = [0.85, 0.1, 0.05]
        state = s.task.after(
            prior, c, np.array([0.0, 0.25, 0.75, 1.0]), np.array([1, 2, 0, 1])
        )
        np.testing.assert_array_equal(state[:3], prior[:3])
        np.testing.assert_array_equal(state[3], c["yes"][3])
