import unittest

import numpy as np
import rtm_repair_twinprobe_policy as p
from rtm_repair_reproduce import compare
from rtm_repair_twinprobe_check import rebuild


def fixture():
    q = np.random.default_rng(7333).random((8, 4, 16))
    signs = np.broadcast_to(
        p.H[None, :, :, None, None] * np.array([1, -1])[None, None, None, :, None],
        (8, 4, 2, 2, 16),
    )
    return q, signs


class Allocate(unittest.TestCase):
    def test_law(self):
        r, x = p.law(p.p.ENV)
        np.testing.assert_allclose(x @ p.HIST, 15 * r, rtol=1e-12)
        np.testing.assert_allclose(x.sum(1), 1, rtol=1e-12)
        np.testing.assert_allclose(r[:3], np.tile([0.25, 0.50, 0.25], (3, 1)))

    def test_paths(self):
        q, m = fixture()
        compare(p.decide(q, m), rebuild(q, m))
        compare(p.decide(q * 0 + 0.5, m), rebuild(q * 0 + 0.5, m))
        with self.assertRaises(ValueError):
            p.decide(q, m * 0)
