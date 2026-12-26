import unittest

import numpy as np
import rtm_repair_apibind_verify as v


class Verify(unittest.TestCase):
    def setUp(self):
        self.idx = np.array([[0, i % 2] for i in range(128)])
        old = {
            "route": np.array([(*r, -1) for r in np.ndindex(8, 2, 2, 2)]),
            "objects": np.full((64, 2), "old"),
            "suffix": np.full(64, "old"),
            "key": [],
            "general": [],
        }
        self.d = v.src.panel(
            [(f"p{i}", f"q{i}", str(i), str(i + 1)) for i in range(32)], self.idx, old
        )

    def test_answers(self):
        v.audit_panel(self.d, self.idx)
        self.d["suffix"][67] = self.d["suffix"][66]
        with self.assertRaises(ValueError):
            v.audit_panel(self.d, self.idx)

    def test_repeated_ticket(self):
        self.d["route"][68:70, 4] = self.d["route"][64, 4]
        with self.assertRaises(AssertionError):
            v.audit_panel(self.d, self.idx)
