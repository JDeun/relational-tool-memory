import unittest

import numpy as np
import rtm_repair_memodaydory_deltawren as k


class Split(unittest.TestCase):
    def test_false_signal(self):
        p = np.eye(35)[[22, 1, 2, 3]]
        p[1] *= 0.25
        p[1, 22] = 0.75
        x = np.ones((3, 35))
        x[:, 1] = 2.0
        w = np.array([0.5, 0.5, 0.0, 0.0])
        _, a = k.read(p, w, x, "ee")
        _, b = k.read(p, w, x, "eh")
        self.assertAlmostEqual(a[1], 585 / 256)
        self.assertAlmostEqual(b[1], 584 / 256)
        self.assertTrue(k.prev.contradict(k.prev.anticipate(w, a), b, w))
        for code in k.PAIRS:
            y, u = k.read(p, w, x, code)
            np.testing.assert_allclose(y, k.reference(p, w, x, code)[0])
            self.assertFalse(
                k.prev.contradict(k.prev.anticipate(w, u), k.proof(p, x, code[1]), w)
            )

    def test_boundary(self):
        p = np.eye(35)[[22, 1, 2, 3]]
        p[2] = 1 / 35
        w = np.ones(4) / 4
        x = np.ones((6, 35))
        x[0, 1] = 0
        x[1, 22] = 0
        for code in k.PAIRS:
            for n in (1, 2, 6):
                a, b = k.read(p, w, x[:n], code)
                c, d = k.reference(p, w, x[:n], code)
                np.testing.assert_allclose(a, c)
                np.testing.assert_allclose(b, d)
                np.testing.assert_allclose(a, k.read(p, w, x[:n], code, False)[0])
        x[1] = 0
        with self.assertRaises(ValueError):
            k.read(p, w, x, "he")

    def test_long(self):
        p = np.eye(2)
        w = np.array([0.7, 0.3])
        for alg in (k.e, k.h):
            for val in (0.5, 2.0):
                _, y = alg.stable(p, w, np.full((2048, 2), val))
                np.testing.assert_allclose(y, 2048 * np.log(val), rtol=0, atol=1e-9)

    def test_paths(self):
        self.assertEqual(k.paths()[-1], (34, 24, 31))
        self.assertEqual(len(k.PAIRS), 4)
