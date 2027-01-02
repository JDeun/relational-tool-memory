import unittest

import numpy as np
import rtm_repair_ruletiming_verify as v


class Audit(unittest.TestCase):
    def test_replay(self):
        rng = np.random.default_rng(7362)
        idx = rng.permutation(np.array(list(np.ndindex(8, 2, 8))))
        idx[:, 2] %= 2
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 251), dtype=np.int8)
        raw[:, :, 1] = raw[:, :, 0]
        selected = np.array([24, 248])
        result = []
        for f in v.p.inputs():
            rate = v.p.controls(f)
            v.verify(f, rate)
            y = v.replay(idx, raw, rate, selected)
            result.append(y)
            np.testing.assert_allclose(
                y, v.s.paired(idx, raw, rate, selected), rtol=0, atol=1e-12
            )
        g = np.stack(result)
        valid = np.array([True, False])
        v.compare(v.check(g, valid), {"groups": g, **v.s.gates(g, valid)})

    def test_gain(self):
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        raw = np.zeros((2, 4, 2, 128, 251), np.int8)
        raw[:, 0, :, :, 3] = 1 - 2 * idx[:, 2]
        c = np.zeros((16, 4, 2), int)
        f = {"category": c, "gain": np.full((16, 12), 0.3)}
        ok, y = v.decompose(idx, raw, f)
        self.assertTrue(ok)
        np.testing.assert_allclose(y, 0.15)
        c[0, 0, 0] = 2
        self.assertFalse(v.decompose(idx, raw, f)[0])
