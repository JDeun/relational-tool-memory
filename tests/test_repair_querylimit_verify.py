import unittest

import numpy as np
from rtm_repair_querylimit_verify import p, verify_gate


class Application(unittest.TestCase):
    def test_branches(self):
        u = np.linspace(-1, 1, 128)
        ch = np.zeros((2, 50, 128), np.int8)
        ch[:, 7] = 1
        selected, decision = p.schedule(ch, u)
        policy = {"selected": selected, "decision": decision}
        verify_gate(policy, ch, u)
        decision[0, 4, 70] = 0
        with self.assertRaisesRegex(ValueError, "branch"):
            verify_gate(policy, ch, u)
        selected[0] = True
        with self.assertRaisesRegex(ValueError, "threshold"):
            verify_gate(policy, ch, u)
