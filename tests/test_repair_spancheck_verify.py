import unittest

import numpy as np
import rtm_repair_spancheck_verify as v


class Audit(unittest.TestCase):
    def test_independent(self):
        rng = np.random.default_rng(7299)
        key = rng.integers(2, size=(5, 128))
        shape = (2, 5, 128, 2, 2)
        f = {
            "part": rng.integers(-1, 2, size=shape),
            "u": rng.random((*shape, 9)),
            "equal": np.tile(rng.random((5, 128, 2)) < 0.6, (2, 1, 1, 1)),
        }
        f["equal"][:, 4] = True
        v.compare(v.s.grade(key, f), v.reduce_errors(key, f))
