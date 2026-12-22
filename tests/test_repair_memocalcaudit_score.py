import unittest

import numpy as np
import rtm_repair_memocalcaudit_score as s


class Effects(unittest.TestCase):
    def test_known(self):
        x = s.p.policy(s.p.prior.scores())
        v = np.broadcast_to(np.array([1, -1])[:, None, None], (2, 64, 2, 4, 9))
        z = {"vote": v}
        a = s.evaluate(z, x, np.zeros((64, 2, 2), bool))["overall"]
        np.testing.assert_allclose(a[0, 0, 1, :, 0, 5], [0.75, 0.75, 0.75, 0.85, 0.95])
        np.testing.assert_allclose(a[..., 0], a[..., 10])
        np.testing.assert_allclose(a[0, 0, 0, :, 0, 5], 1)
        np.testing.assert_allclose(a[0, 0, 1, :, 0, 9], s.p.QUALITY)
        b = s.evaluate(z, x, np.ones((64, 2, 2), bool))["overall"]
        np.testing.assert_allclose(b[..., 0], b[..., 8])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.mix(np.zeros(1), np.zeros(1), np.zeros(1))
