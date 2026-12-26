import unittest

import numpy as np
import rtm_carry_online_budget_repair_midrank as trial


class TestMidrank(unittest.TestCase):
    def test_weighted_ties_and_tails(self):
        t = trial.ranks(np.array([1.0, 1.0, 3.0]), np.array([0.1, 0.2, 0.7]))
        np.testing.assert_allclose(trial.rank(t, np.arange(5)), [0, 0.15, 0.3, 0.65, 1])

    def test_direction_and_weakest_rank(self):
        t = trial.ranks(np.arange(5), np.ones(5))
        x = np.array([[0, 0, 1, 1], [0, 0, 2, 1], [0, 0, 0, 1], [0, 0, 4, 1]])
        y = np.array([[0, 0, 3, 1], [0, 0, 1, 2], [0, 0, 4, 1], [0, 0, 3, 1]])
        np.testing.assert_allclose(trial.joint(x, y, t, t), [0.3, 0, 0, 0.7])
        np.testing.assert_allclose(trial.joint(x, y, t, t), trial.joint(y, x, t, t))
