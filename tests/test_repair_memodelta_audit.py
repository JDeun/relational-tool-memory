import unittest

import numpy as np
import rtm_repair_memodelta_audit as a


class AuditTest(unittest.TestCase):
    def test_same_candidate(self):
        runs = np.tile(["(7,)", "2", "2"], (32, 3, 1))
        d = {"runs": runs, "testPhi": np.tile(a.features("(7,)", "2"), (32, 3, 2, 1))}
        r = {"logits": np.zeros((10, 2, 1024, 2)), "replayError": np.zeros(1024)}
        y = np.zeros((32, 2, 2, 2, 2, 2, 9), int)
        self.assertEqual(a.audit(d, r, y)["unambiguous"], 0)
        r["logits"][2, 0, 0, 1] = 1e-6
        with self.assertRaises(ValueError):
            a.audit(d, r, y)
        r["logits"][2, 0, 0, 1] = 0
        r["logits"][4, 0, 0, 1] = 1e-6
        with self.assertRaises(ValueError):
            a.audit(d, r, y)
