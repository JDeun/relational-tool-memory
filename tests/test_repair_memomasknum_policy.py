import unittest

import numpy as np
import rtm_repair_memomasknum_policy as p


class Lock(unittest.TestCase):
    def test_transfer(self):
        d = p.io.load(p.src.DEST, p.PINS[7900])
        import rtm_repair_memomasknum_verify as independent

        a, b, ref = independent._controls(d)
        coef, old, m = p.controls(d)
        masked = independent._masked(d["testKey"][..., 0, :, :], a)
        for x, y in ((coef, a), (old, b), (m[..., 1:], ref), (m[..., 0], masked)):
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
        before = d["testKey"].copy()
        d["testKey"][..., 0, :, 19:33] += 1
        d["testKey"][..., 1, :, 19:33] -= 1
        after = p.controls(d)[2]
        np.testing.assert_array_equal(m[..., 0], after[..., 0])
        self.assertTrue(np.any(m[..., 1] != after[..., 1]))
        self.assertFalse(np.array_equal(before, d["testKey"]))

    def test_failed(self):
        with self.assertRaises(ValueError):
            p.policy({}, [])

    def test_weights(self):
        data = {
            "testKey": np.zeros(1),
            "trainKey": np.ones((1024, 3, 57)),
            "trainMass": np.ones((1024, 2)),
        }
        with self.assertRaises(ValueError):
            p.controls(data)
