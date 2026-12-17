"""Gate boundaries are conjunctive over every control and protected phase."""

import unittest

import rtm_age_audit_joint_score as score


class GateTests(unittest.TestCase):
    def test_joint_gate(self):
        ok = {
            "gain": 0.0005,
            "bounds": [0.0001, 0.0009],
            "families": [0.0002, 0, 0.0008, 0.001],
        }
        safe = {"n": 1, "gain": 0}
        self.assertTrue(score.adopted({"a": ok}, {"b": safe}))
        for bad in (
            {"gain": 0.0004999},
            {"bounds": [0, 0.001]},
            {"families": [0.01, -1e-8]},
        ):
            self.assertFalse(score.adopted({"a": ok, "b": ok | bad}, {"c": safe}))
        for bad in ({"n": 0}, {"gain": -1e-12}):
            self.assertFalse(score.adopted({"a": ok}, {"b": safe, "c": safe | bad}))
