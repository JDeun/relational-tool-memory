import unittest

import numpy as np
from rtm_repair_memodriftjoint_verify import check_history
from rtm_repair_memodriftprobe_policy import acquire, generate


class CheckTrace(unittest.TestCase):
    def test_fault(self):
        d = {
            "keys": np.ones((768, 8), int),
            "preferred": ["slate"] * 768,
            "transport": ["mcp"] * 768,
        }
        env = generate(42, refresh=0.25, uniform=0.125, error=0.1875)
        h = acquire(d, env, lambda t, s, p, m, l, q: m == 3)
        z = {"truth": env[1], "regime": env[2], "noise": env[3]}
        check_history(d, h, z, env)
        h["receipts"][1, 3, 0] ^= 1
        with self.assertRaises(AssertionError):
            check_history(d, h, z, env)
