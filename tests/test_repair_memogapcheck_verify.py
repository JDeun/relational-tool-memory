import unittest

import numpy as np
from rtm_repair_memogapcheck_verify import rebuild, validate
from test_repair_memogapcheck_score import run


class Independent(unittest.TestCase):
    def test_gate(self):
        h, d, x, a, z, out = run()
        validate(d, x, np.arange(128) // 8, a["actions"], a["choice"], h, 0)
        for s in (0, 1):
            rebuild(s, h, z, out)
        h["gate"][0, 0, 32, 0] = 5
        with self.assertRaises(AssertionError):
            rebuild(0, h, z, out)
