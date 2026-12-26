import unittest

import numpy as np
import rtm_repair_latepair_verify as v


class Replay(unittest.TestCase):
    def test_all(self):
        idx = np.repeat(list(np.ndindex(8, 2, 2)), 4, 0)
        choices = np.random.default_rng(7191).integers(-1, 2, (2, 118, 128))
        passed = np.array([True, False])
        result = v.score.evaluate(choices, idx, passed)
        v.verify(result, v.totals(choices, idx), passed)
        result["leave46"][0, 0, -1] += 0.1
        with self.assertRaisesRegex(ValueError, "leave46"):
            v.verify(result, v.totals(choices, idx), passed)
