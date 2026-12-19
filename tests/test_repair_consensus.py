import unittest

import numpy as np
import rtm_carry_online_budget_repair_consensus as trial


class TestConsensus(unittest.TestCase):
    def test_all_pairs(self):
        a, b = np.meshgrid(np.arange(3), np.arange(3))
        np.testing.assert_array_equal(trial.agree(a, b), np.diag([0, 1, 2]))
        np.testing.assert_array_equal(trial.agree(a, b), trial.agree(b, a))

    def test_only_correct_inverse_counts(self):
        data = np.tile(np.array([0, 1, 2]), (2, 16, 1))
        no = np.zeros_like(data)
        ans = trial.measure((-data) % 3, data, no)
        np.testing.assert_allclose(ans, np.tile([2 / 3, 0, 2 / 3, 0], (4, 1)))
        np.testing.assert_array_equal(trial.measure(data, data, no), 0)

    def test_comparators(self):
        samples = {
            k: np.zeros((4, 4))
            for k in (
                *trial.PAIRS,
                *(trial.model(i, c) for i in range(2) for c in "ID"),
            )
        }
        samples["II"][:] = 1
        samples["IC"][:] = 1
        d = trial.assess({s: samples for s in trial.old.SCENARIOS})
        self.assertFalse(d["II"]["pass"])
        self.assertTrue({"DI", "ID", "IC", "CI", "DD"}.issubset(d["II"]["controls"]))
