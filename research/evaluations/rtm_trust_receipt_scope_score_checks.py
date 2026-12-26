"""Test the development gate with synthetic scores only."""

import unittest

import numpy as np
import rtm_trust_receipt_scope_score as test


class TestDevelopmentGate(unittest.TestCase):
    def test_gate(self):
        k = test.train.PRIMARY
        names = [k, "always_a", "always_b", "scope_off", "off"] + list(
            map(str, range(33))
        )
        acts = {a: np.zeros((8, 16, 2), int) for a in names}
        acts[k][..., 1] = 1
        y = np.zeros((8, 16, 64))
        phase = y.copy()
        phase[:, :4] = 3
        phase[:, 4:8] = 4
        f = np.zeros((8, 16, 2), bool)
        f[:, ::2, 0] = True
        arms = {name: y + 0.3 for name in [*names, "none", "both"]}
        arms["scope_current"] = arms.pop("1")
        arms["scope_mean"] = arms.pop("2")
        acts["scope_current"] = acts.pop("1")
        acts["scope_mean"] = acts.pop("2")
        arms[k] = y + 0.2

        def evaluate():
            return test.evaluate(arms, acts, f, y, phase, np.full((4, 8), 0.125))

        self.assertTrue(evaluate()["pass"])
        arms["scope_off"][phase == 4] = 0.19
        self.assertFalse(evaluate()["guard"])
        arms["scope_off"] = y + 0.3
        arms["off"] = y + 0.2
        self.assertFalse(evaluate()["pass"])
        self.assertTrue(evaluate()["aux"])
        acts[k][:] = 0
        with self.assertRaises(AssertionError):
            evaluate()
