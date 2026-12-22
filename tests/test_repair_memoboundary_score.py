import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoboundary_score as s


def synthetic():
    a = np.zeros((64, 2, 2, 3), int)
    a[..., 2] = 1
    with patch.object(s.p, "execute", return_value=a[:, :, 0]):
        return s.p.policy({"runs": a}, None)


class TestCoupled(unittest.TestCase):
    def test_shared(self):
        z = synthetic()
        r, p = s.behavior(z)
        np.testing.assert_array_equal(r[4], 0.75)
        np.testing.assert_array_equal(p[:, 0, 0], 1.0)
        self.assertEqual(r[0, 1, 0], 0.75)
        self.assertEqual(r[-1, 4, 0], 1.0)
        self.assertEqual(r[-1, 4, 1], 0.5)
        np.testing.assert_array_equal(r[-1, :, 6], r[0, :, 6])

    def test_xor(self):
        v = np.zeros((2, 4, 1024, 20), np.int8)
        v[..., 0] = s.target()
        y = s.evaluate({"vote": v}, synthetic())
        np.testing.assert_allclose(y["response"][..., 0, 0], y["parity"].mean(1))
        np.testing.assert_array_equal(y["double"][:, 4], 0.25)
        np.testing.assert_array_equal(y["double"][:, 3], 0.0)

    def test_broken(self):
        z = synthetic()
        z["direction"][0, :, 3] = 1.0
        with self.assertRaises(AssertionError):
            s.behavior(z)
