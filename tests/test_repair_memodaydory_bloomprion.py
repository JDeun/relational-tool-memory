import unittest

import numpy as np
import rtm_repair_memodaydory_bloomprion as b


class Guard(unittest.TestCase):
    def test_skipped(self):
        p = np.array([[0.97, 0.01, 0.01, 0.01]])
        x = b.apply(None, [], p, [], None, None, ~b.cert.safe(p).all(1))
        np.testing.assert_array_equal(x, p)

    def test_zero(self):
        p = np.array([[0.1, 0.2, 0.3, 0.4]])
        x = b.apply(None, [b.f.vec(p)] * 3, p, [], None, (0, 0), np.array([True]))
        np.testing.assert_allclose(x, p)
