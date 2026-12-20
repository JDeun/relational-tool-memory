import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_twin_forecast as f
import torch


class TestPrefixAccess(unittest.TestCase):
    def test_excluded_intervention_cannot_change_a_prediction(self):
        torch.set_num_threads(1)
        m = f.memory.make_memory()
        for s in range(4):
            for axis in range(2):
                cases = [
                    f.forecast(m, (s, axis), (0,) * 9, c, t)
                    for c, t in ((0, 0), (0, 1), (1, 0), (1, 1))
                ]
                for j, k in ((0, 1), (2, 3)):
                    np.testing.assert_array_equal(
                        cases[j]["predictions"][[0, 3, 6, 9, 10]],
                        cases[k]["predictions"][[0, 3, 6, 9, 10]],
                    )
                for j, k in ((0, 2), (1, 3)):
                    np.testing.assert_array_equal(
                        cases[j]["predictions"][[1, 4, 7, 9, 10]],
                        cases[k]["predictions"][[1, 4, 7, 9, 10]],
                    )
                self.assertEqual(
                    [x["outside"] for x in cases], [False, True, True, False]
                )
                self.assertEqual([x["retained"][2] for x in cases], [9, 7, 9, 8])
                for i, item in enumerate(cases):
                    np.testing.assert_array_equal(item["predictions"][7], i % 2)

    def test_unregistered_control_is_rejected(self):
        with self.assertRaises(ValueError):
            f.branch(None, (), (), {1: None})
