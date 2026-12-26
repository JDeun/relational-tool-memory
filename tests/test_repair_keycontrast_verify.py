import unittest

import numpy as np
import rtm_repair_keycontrast_verify as v


class Replay(unittest.TestCase):
    def test_agree(self):
        r = np.random.default_rng(7398)
        a = r.integers(-1, 2, (2, 128, 2, 9))
        u = r.integers(-1, 2, (2, 128, 256))
        route = np.array(list(np.ndindex(40, 2, 2, 2)))
        v.compare(v.recount(a, u), v.s.evaluate(route, {"votes": a, "null": u}))
