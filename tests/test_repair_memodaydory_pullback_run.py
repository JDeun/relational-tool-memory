"""Exercise the sealed derivative workflow on tiny unregistered inputs."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_pullback_audit as audit
    import rtm_repair_memodaydory_pullback_run as run


@unittest.skipIf(torch is None, "requires torch")
class TrainTest(unittest.TestCase):
    def test_training_and_row_paths(self):
        learn = (2348, 2349)
        test = (2398, 2399)
        with patch.object(core, "YN", (1, 2)), patch.object(run, "PLANS", ((5, 20),)):
            for name in run.TOL:
                dtype = getattr(torch, name)
                t = run.learn(dtype, learn)
                with (
                    patch.object(
                        run.base, "answer", side_effect=RuntimeError("Evaluation label")
                    ),
                    patch.object(
                        run, "jacobian", side_effect=RuntimeError("Late derivative")
                    ),
                ):
                    e = run.read(dtype, t, test)
                d = run.diagnose(dtype, t, test)
                result = audit.check(t, e, d, name, learn, test)[0]
                self.assertTrue(result["valid"])
                self.assertEqual(len(result["arms"]), 13)
                self.assertEqual(result["arms"]["signed"], result["arms"]["restore"])
                with self.assertRaises(ValueError):
                    audit.check(t, e, d, name, learn, learn)
                bad = {**t, "p0_slope": t["p0_slope"] + 0.01}
                with self.assertRaises(AssertionError):
                    audit.check(bad, e, d, name, learn, test)
                e["p0_cut_calls"][0, 3, 33] += 1
                with self.assertRaises(ArithmeticError):
                    audit.check(t, e, d, name, learn, test)

    def test_linear_prediction_is_not_a_global_bound(self):
        test = audit.inspect_direction(
            np.ones((1, 8)),
            np.zeros((1, 8, 3)),
            np.array([1.0, 0.0, 0.0]),
            np.zeros((1, 8)),
            np.ones((1, 8)),
        )
        self.assertEqual(test["withinBound"], 0)
        self.assertEqual(test["changesBeyondLinearBound"], 8)

    def test_missing_seals(self):
        for seals in ([], ["x", "y"]):
            with self.assertRaises(ValueError):
                audit.audit(None, seals)
