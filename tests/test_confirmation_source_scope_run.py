import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_run as m
import torch


class TestScopeRun(unittest.TestCase):
    @torch.no_grad()
    def test_blinded_hypotheses(self):
        torch.set_num_threads(1)
        a, b = m.make_memory(), m.make_memory()
        for i, bits in enumerate([(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)]):
            # Synthetic history. No actual intervention or target calls here.
            session = m.Session(a, b, (0, 1), (0,) * 9, 1)
            for _ in range(2):
                j, plan = session.choose()
                session.receive(j, plan, bits[j])
            result = session.finish()
            self.assertEqual(result["predicted"], i)
            self.assertEqual(result["actions"], [1, 0 if i < 2 else 2])
            self.assertEqual(list(result["survivors"]), [(2, i < 2), (1, True)])
            self.assertEqual(len(a.observations), 12)
            self.assertLessEqual(max(result["stateError"]), 1e-7)
            self.assertTrue(result["keep"][:4].all())
            self.assertEqual(result["keep"][4:7].all(), i != 3)
            self.assertEqual(result["keep"][9], i == 3)
            np.testing.assert_array_equal(result["predictions"][-1], float(i == 3))
            self.assertNotEqual(result["badCause"], i)

    @torch.no_grad()
    def test_invalid_receipt_and_duplicate(self):
        a, b = m.make_memory(), m.make_memory()
        session = m.Session(a, b, (3, 0), (1,) * 9, 0)
        j, plan = session.choose()
        with self.assertRaises(ValueError):
            session.receive((j + 1) % 3, plan, 1)
        session.receive(j, plan, 1)
        with self.assertRaises(ValueError):
            session.receive(j, plan, 1)
        with self.assertRaises(ValueError):
            session.finish()

    def test_no_implicit_execution(self):
        with self.assertRaises(ValueError):
            m.replay()
