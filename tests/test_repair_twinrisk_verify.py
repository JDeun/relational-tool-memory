import unittest

import numpy as np
import rtm_repair_twinrisk_verify as v


class ShiftCheck(unittest.TestCase):
    def test_replay(self):
        r = np.random.default_rng(7224)
        q = r.random((4, 16))
        copy = np.linspace(0, 1, 17)
        m = np.tile(
            v.p.old.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        f = v.p.decide(q, m, copy)
        idx = r.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        bank = r.integers(-1, 2, (2, 4, 149, 128))
        passed = np.ones(2, bool)
        y = v.confirm(idx, bank, passed, *v.check(f, q, copy))
        v.compare(v.score.evaluate(idx, bank, f, passed), y)
        f["estimate"][0, 3] = 0.9
        with self.assertRaises(ValueError):
            v.check(f, q, copy)
