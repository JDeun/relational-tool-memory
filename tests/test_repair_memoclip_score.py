import unittest

import numpy as np
import rtm_repair_memoclip_score as s
from test_repair_memoclip_verify import fixture, verify


class CostTest(unittest.TestCase):
    def test_protection(self):
        r = [fixture(), fixture(0.25)]
        z = s.p.policy(r)
        y = s.evaluate(z, r)
        verify.verify({"styles": np.arange(32) % 16}, r, z, y)
        np.testing.assert_array_equal(y["protected"], [True, False])
        r[0]["alteredIds"][2, 0, 0] += 1
        self.assertFalse(s.evaluate(z, r)["protected"].any())

    def test_impossible(self):
        r = [fixture(), fixture(0.25)]
        r[0]["tvBlocks"] += 1
        with self.assertRaises(ValueError):
            s.evaluate(s.p.policy(r), r)
