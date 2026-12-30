import unittest

import numpy as np
import rtm_repair_memodaydory_rosewillowauk as b


class Echo(unittest.TestCase):
    def test_threshold(self):
        u = np.array([0.8, 0.8])
        flag = np.ones(2, int)
        p = np.array([0.18, 0.4])
        _, no, _ = b.reverse(u, flag, p, 0.8)
        np.testing.assert_array_equal(no * 1.5 > 1.0, [False, True])
        np.testing.assert_allclose(no / (1.0 - no), 4.0 * (1 + 4 * p) / (4 + p))

    def test_recovery(self):
        flat = np.full(13, 1.0 / 13)
        old = np.eye(13)[-1]
        X = np.zeros((8, 6), int)
        y = np.array([0, 1, 0, 0, 0, 0, 0, 0])
        w = b.echo.infer(X, y, 0.6 * old + 0.4 * flat)
        v = b.active.versions(w, old, X, y)
        p = b.echo.matrix(X[:1]) @ np.column_stack(
            [w, v["corrected"], v["undo"], v["reapply"]]
        )
        np.testing.assert_array_equal(p[0] > 2.0 / 7, [False, True, False, True])

    def test_device(self):
        s = 207956001
        t = b.fast.gate.a.c.fit(s + 50)
        for k in (0, 3, 6):
            row = b.trial(s + 100 * k, k, t, b.fast.sensor.learn(s), 56)
            self.assertEqual(row["info"]["echo"][9], 16)
            self.assertFalse(any(row["info"]["safeundo"]))
