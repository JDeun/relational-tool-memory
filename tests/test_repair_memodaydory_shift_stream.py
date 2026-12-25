"""Small analytic checks of the blocked response, independent of width 3072."""

import unittest

import numpy as np
from rtm_repair_memodaydory_shift_stream import project
from rtm_repair_memodaydory_shift_stream_study import propose, streaming


class ProjectionTests(unittest.TestCase):
    def test_incomplete_last_block(self):
        rng = np.random.default_rng(990000)
        for d in (1, 17, 33):
            p, h = rng.normal(size=(2, 4, d)).astype(np.float32)
            e = np.array([-1, 1, 1, -1], np.int8)
            size = 5 * d + 1
            w = {
                "g": rng.normal(size=size),
                "ma": rng.normal(size=(size, 2)),
                "d": rng.normal(size=size),
                "read": rng.normal(size=(7, d)),
            }
            s = streaming(p, h, e, w)
            ref = propose(p, h, e, w)
            for k in ref:
                np.testing.assert_allclose(ref[k], s[k], rtol=1.0e-7, atol=1.0e-11)
            b = project(p, h, e, w, block=3)
            reduced = project(p, h, e, w, block=3, row_norm=True)
            for key, value in reduced.items():
                np.testing.assert_allclose(value, s[key], rtol=1.0e-7, atol=1.0e-11)
            for k in b:
                np.testing.assert_allclose(b[k], s[k], rtol=1.0e-7, atol=1.0e-11)
            with self.assertRaises(ValueError):
                project(p, h, e, w, block=0)
            h[0, 0] = np.nan
            with self.assertRaises(ValueError):
                project(p, h, e, w, block=1)
