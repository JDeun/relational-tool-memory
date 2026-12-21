import unittest

import numpy as np
import rtm_repair_querylimit_score as s
from rtm_repair_querylimit_counts import totals


class Ceilings(unittest.TestCase):
    def test_independent(self):
        rng = np.random.default_rng(7181)
        ch = rng.integers(-1, 2, (2, 50, 128))
        i = np.array(list(np.ndindex(8, 2, 8)))
        i[:, 2] %= 2
        u = rng.uniform(-1, 1, 128)
        active = rng.random((2, 128)) > 0.5
        ch[:, 7][~active] = ch[:, 8][~active]
        passed = np.array([True, False])
        got = s.evaluate(ch, s.p.schedule(ch, u)[1], active, i, passed)
        for k, x in totals(ch, u, active, i, passed).items():
            np.testing.assert_array_equal(got[k], x)
        active[:] = False
        with self.assertRaisesRegex(ValueError, "without"):
            s.evaluate(ch, s.p.schedule(ch, u)[1], active, i, passed)
