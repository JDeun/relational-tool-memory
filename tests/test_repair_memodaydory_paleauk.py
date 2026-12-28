import unittest

import numpy as np
import rtm_repair_memodaydory_paleauk as a
import torch


class Trust(unittest.TestCase):
    def test_frame(self):
        rng = np.random.default_rng(113199001)
        q = a.b.vec(rng.normal(size=(16, 4, 3)))
        q[0] = 0
        q[1] = 1
        s = a.b.vec(rng.normal(size=(16, 4, 3, 2)))
        ref = s.clone()
        trust = rng.random(16)
        saved = a.replace(s, q, a.b.vec(trust))
        np.testing.assert_array_equal(trust, a.read(s, q))
        torch.testing.assert_close(a.w.read(s, q), a.w.read(ref, q), rtol=0, atol=1e-12)
        a.replace(s, q, saved)
        torch.testing.assert_close(s, ref, rtol=0, atol=1e-12)
