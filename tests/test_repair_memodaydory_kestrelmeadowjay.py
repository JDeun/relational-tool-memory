import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_kestrelmeadowjay as x


class Conflict(unittest.TestCase):
    def test_odds(self):
        a = np.array([0.2, 0.8, 0.5])
        v = np.array([[0.1, 0.5, 0.6], [0.3, 0.4, 0.6]])
        new = np.full(3, 0.55)
        mask = np.array([True, False, True])
        z = x.rescale(v, a, new, mask)
        np.testing.assert_array_equal(v[:, 1], z[:, 1])
        np.testing.assert_allclose(
            z[0, mask] / z[1, mask], (v[0] / v[1] * (1 - a) / a * 0.55 / 0.45)[mask]
        )
        np.testing.assert_allclose(x.rescale(z, new, a, mask), v)

    def test_empty(self):
        v = np.ones((2, 5))
        a = np.zeros(5)
        np.testing.assert_array_equal(x.rescale(v, a, a, a > 0), v)

    def test_joint_effect(self):
        p = np.array([0.8, 0.4, 0.55])
        v = np.stack((p, 1 - p))
        z = x.rescale(v, p, np.full_like(p, 0.55), np.ones(len(p), bool))
        np.testing.assert_allclose(z[0], 0.55)

    def test_split(self):
        seed = 239166001
        flags = [x.shifted(seed + 100 * k, k) for k in range(8)]
        self.assertEqual(sum(flags[::2]), 2)
        self.assertEqual(sum(flags[1::2]), 2)

    def test_held_out_pair(self):
        seed = 239166001
        job = x.environment(seed + 100, 1, 32)
        w = job.observe()
        coef = np.array([[0.3, 0.2, 0.4], [0.2, -0.1, 0.3]])
        acts = np.arange(64) % 3
        y = np.ones(64)
        use = np.ones(64, bool)
        a, _ = x.peers(w, coef, acts, y, use, True)
        y[8:10] *= -1
        b, _ = x.peers(w, coef, acts, y, use, True)
        np.testing.assert_array_equal(a[8:10], b[8:10])

    def test_study(self):
        seed = 239166001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                r = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
                self.assertLessEqual(r["events"][3], r["events"][2])
