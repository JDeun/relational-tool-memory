import unittest

import numpy as np
import rtm_repair_deferkeep_score as s
from rtm_repair_deferkeep_counts import totals


class Deferred(unittest.TestCase):
    def test_recount(self):
        rng = np.random.default_rng(7148)
        d = rng.integers(-1, 2, (2, 4, 2, 2, 14, 25, 128), dtype=np.int8)
        st = rng.integers(0, 9, (4, 2, 2, 14, 16), dtype=np.int8)
        idx = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        args = (
            d,
            st,
            idx,
            s.p.first.old.old.old.MIX,
            s.p.first.old.old.NOISE,
            np.array([True, False]),
        )
        got = s.evaluate(*args)
        for k, x in totals(*args).items():
            np.testing.assert_array_equal(got[k], x)

    def test_instant_credit(self):
        idx = np.zeros((128, 3), int)
        d = np.full((2, 4, 2, 2, 11, 23, 128), -1, np.int8)
        d[:, :, :, :, 10, :, :3] = 1
        live = np.zeros((4, 2, 2, 11, 128), bool)
        live[:, :, :, 10, 1] = True
        past = {
            "decision": d,
            "live": live,
            "mix": s.p.first.old.old.old.MIX,
            "noise": s.p.first.old.old.NOISE,
        }
        got = s.immediate(past, idx, np.array([0, 10, 10]))
        self.assertFalse(got[:, :, :, 0].any())
        self.assertTrue((got[:, :, :, 1:] == np.array([1, 2]) / 128).all())
