"""R1359 nested probability checks."""

import unittest

import numpy as np
import rtm_trust_nested as study


class NestedChecks(unittest.TestCase):
    def test_all_supports(self):
        for i in range(1, 16):
            m = np.array([(i >> j) & 1 for j in range(4)], dtype=float)
            z = (m[:, None] / m.sum() * [0.25, 0.75])[None, :, :]
            zero = np.zeros(1)
            np.testing.assert_allclose(
                study.update(z, zero, zero)[0], z, rtol=0, atol=1e-12
            )
            for x in (-1.0, 1.0):
                p, _ = study.update(z, np.array([x]), np.array([-x]))
                np.testing.assert_array_equal(p[z == 0], 0.0)
                self.assertAlmostEqual(p[0, :, 1].sum(), 0.75)

    def test_projection(self):
        z = np.full((1, 4, 2), 0.125)
        signal = np.array([np.log(3.0) / 16])
        p, flag = study.update(z, -signal, signal)
        self.assertTrue(flag[0])
        np.testing.assert_allclose(
            p.sum(2), [[0.375, 0.3125, 0.3125, 0.0]], rtol=0, atol=1e-12
        )
        q, flag = study.update(z, signal, -signal)
        self.assertFalse(flag[0])
        np.testing.assert_allclose(
            q.sum(2), [[0.1, 0.125, 0.125, 0.65]], rtol=0, atol=1e-12
        )

    def test_no_return(self):
        z = np.array([[[0.5, 0], [0.1, 0.15], [0.25, 0], [0, 0]]])
        p, flag = study.update(z, np.array([0.1]), np.array([0.0]))
        self.assertFalse(flag[0])
        self.assertEqual(p[:, 3].sum(), 0.0)
        self.assertAlmostEqual(p[:, 1].sum(), p[:, 2].sum())
