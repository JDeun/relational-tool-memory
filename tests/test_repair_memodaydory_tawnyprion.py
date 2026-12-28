import unittest

import numpy as np
import rtm_repair_memodaydory_tawnyprion as q


class Anchor(unittest.TestCase):
    def test_unseen(self):
        rng = np.random.default_rng(82399001)
        v = q.d.train(rng)
        rates = q.maps(v)
        np.testing.assert_array_equal(q.shift(v, rates[0]).rate, v.rate)
        w, _ = q.update(rates, q.controls(rng, 4)[:0])
        np.testing.assert_allclose(w, [0.5, 0.25, 0.25])

    def test_symmetric(self):
        r = np.full((3, 2, 3, 2), 0.65)
        w, _ = q.update(r, np.ones((5, 2, 3, 2)))
        np.testing.assert_allclose(w, [0.5, 0.25, 0.25])
