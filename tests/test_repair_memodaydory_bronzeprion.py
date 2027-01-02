import unittest

import numpy as np
import rtm_repair_memodaydory_bronzeprion as t


class Same(unittest.TestCase):
    def test_gate(self):
        a = {
            "pair": np.array([1, 0, 0]),
            "fact": np.array([1, 1, 1]),
            "direct": np.array([1, 0, 1]),
            "internal": np.array([0, 1, 1]),
        }
        r = t.restricted(a)
        np.testing.assert_array_equal(r["gate_internal"], [1, 1, 0])
        np.testing.assert_array_equal(r["gate_pair"], a["pair"])
