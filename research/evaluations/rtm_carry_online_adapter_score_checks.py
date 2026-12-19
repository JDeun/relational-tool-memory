"""R2091. Exact boundary conditions of registered development gates."""

import unittest

import rtm_carry_online_adapter_score as study


class RecoveryGates(unittest.TestCase):
    def test_boundaries(self):
        rows = {
            k: {
                "panels": [-0.0005, 0.0, 0.0],
                "recovered": {"mean": 0.0005, "bounds": [0.00001, 0.0007]},
            }
            for k in study.model.NAMES[1:]
        }
        for k in study.score.PROTECT:
            rows["restore"][k] = {"n": 1, "mean": 0.0}
        self.assertTrue(all(study.gates(rows).values()))
        rows["latest"]["recovered"]["mean"] = 0.000499
        rows["relationOff"]["recovered"]["bounds"][0] = 0.0
        rows["exact"]["panels"][1] = -0.0005001
        rows["restore"]["novel"]["mean"] = -1e-12
        self.assertFalse(any(study.gates(rows).values()))
