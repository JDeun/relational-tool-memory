import unittest

import numpy as np
import rtm_repair_rulebatch_verify as v


class Audit(unittest.TestCase):
    def test_cross(self):
        rng = np.random.default_rng(7365)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        idx = rng.permutation(idx)
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 251), dtype=np.int8)
        raw[:, :, 1] = raw[:, :, 0]
        passed = np.array([True, False])
        for f in v.p.timing.inputs():
            a = v.p.actions(f)
            v.verify(f, a)
            m = v.counts.reduce(f, a)
            z = v.s.mix(f, a)
            np.testing.assert_allclose(m, z, atol=1e-12, rtol=0)
            h = v.counts.groups(idx, raw, m)
            g = v.s.group(idx, raw, z)
            np.testing.assert_allclose(h, g, atol=1e-12, rtol=0)
            v.compare(v.gates(h, passed), v.s.gates(g, passed))

    def test_scope(self):
        raw = np.zeros((2, 4, 2, 128, 251))
        raw[0, 0, 1, :, 4:6] = 1
        self.assertFalse(v.s.available(raw).any())
        raw[0, 0, 1, :, 3] = 1
        with self.assertRaises(ValueError):
            v.s.available(raw)
