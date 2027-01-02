"""Small unrelated exercises for the delayed cut collection and its independent checks."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_cut_audit as audit
    import rtm_repair_memodaydory_cut_run as run


@unittest.skipIf(torch is None, "requires torch")
class DelayedTests(unittest.TestCase):
    def test_slope(self):
        self.assertEqual(run.slope(np.zeros(2), np.ones(2)), 0)
        self.assertEqual(run.slope(np.arange(4.0), np.arange(4.0) * -3), -3)

    def test_full_dense_and_selected(self):
        train = (8411, 8412, 8413)
        test = (8425, 8426)
        for name in run.TOL:
            with (
                self.subTest(name=name),
                patch.object(core, "YN", (1, 2)),
                patch.object(run, "PLANS", ((5, 20), (34, 42))),
            ):
                dtype = getattr(torch, name)
                t = run.train(dtype, train)
                with patch.object(
                    run,
                    "answer",
                    side_effect=RuntimeError("Unexpected eval label access"),
                ):
                    e = run.evaluate(dtype, t, test)
                row = audit.audit_group(t, e, name, train, test)
                for result in row:
                    self.assertTrue(result["intact"])
                    self.assertEqual(result["arms"]["write"], result["arms"]["restore"])
                    self.assertIn("frontier", result["arms"]["fit"])
                e["0_cut_calls"][0, 2, 23] += 1
                with self.assertRaises(ArithmeticError):
                    audit.audit_group(t, e, name, train, test)
                e["0_cut_calls"][0, 2, 23] -= 1
                t["slopes0"][0] += 1
                with self.assertRaises(AssertionError):
                    audit.audit_group(t, e, name, train, test)

    def test_wrong_order_is_visible(self):
        src = np.arange(8, dtype=np.int64)
        with self.assertRaises(ArithmeticError):
            audit.identical(src, src[::-1])
