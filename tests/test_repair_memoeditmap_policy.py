import unittest

import numpy as np
import rtm_repair_memoeditmap_policy as p


def case():
    return {
        "editLogit": np.zeros((4, 1024, 2, 2)),
        "contextSignal": np.zeros((4, 3, 1024, 2, 3)),
        "contextLogits": np.zeros((4, 3, 4, 1024, 2)),
        "signals": np.zeros((4, 1024, 2, 6)),
        "weightDifference": np.zeros((3, 1024, 2)),
    }


class TestPolicy(unittest.TestCase):
    def test_symmetric(self):
        self.assertEqual(len(p.METHODS), 37)
        r = case()
        r["contextLogits"][0, 1, :, 0, 0] = [1, 2, 3, 8]
        out = p.variants(r, np.zeros((2, 3, 3)))
        np.testing.assert_array_equal(out[0, 0], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    def test_orientation(self):
        r = case()
        r["contextSignal"][:] = 1
        r["signals"][..., 3:] = 1
        out = p.variants(r, np.ones((2, 3, 3)))
        self.assertEqual(out[0, 0, 10], 9)
        self.assertGreater(out[0, 0, 4], 0)
        np.testing.assert_allclose(out[:, ::2], -out[:, 1::2])

    def test_leak(self):
        r = case()
        r["contextSignal"][0, 2, 0, 0, 2] = 1
        with self.assertRaises(AssertionError):
            p.variants(r, np.zeros((2, 3, 3)))

    def test_swapped(self):
        r = case()
        r["editLogit"][2, 0] = 1.25
        with self.assertRaises(AssertionError):
            p.variants(r, np.ones((2, 3, 3)))

    def test_direct(self):
        d = {"edit": np.ones((64, 2, 2, 10)), "coef": np.ones(10)}
        d["edit"][:, :, 1] *= -1
        x, y = p.direct(d)
        np.testing.assert_array_equal(y, p.prior.target())
        np.testing.assert_array_equal(abs(x), 1)
