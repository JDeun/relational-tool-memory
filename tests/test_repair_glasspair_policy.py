import unittest

import numpy as np
import rtm_repair_glasspair_policy as s


class Reversal(unittest.TestCase):
    def test_exact_difference(self):
        d, u, z = s.prior.read.layer.rows(64).T.astype(float)
        signal = np.column_stack([u, u * z])
        bias = np.column_stack([d, d * 2])
        x = np.stack([signal + bias, signal * 2 - bias, signal - bias * 3])
        m, odd, even = s.components(x).transpose(1, 0, 2, 3)
        np.testing.assert_allclose(m, odd + even)
        np.testing.assert_allclose(odd, np.stack([signal, signal * 2, signal]))
        np.testing.assert_allclose(even, np.stack([bias, -bias, -3 * bias]))
        with self.assertRaises(ValueError):
            s.components(x[:, :-1])

    def test_shift_invariance(self):
        rng = np.random.default_rng(29)
        x = rng.normal(size=(3, 1024, 2))
        shift = np.repeat(rng.normal(size=(3, 256, 2)), 4, axis=1)
        a, b = s.components(x), s.components(x + shift)
        np.testing.assert_allclose(a[:, 1], b[:, 1], atol=1e-12)
        self.assertGreater(abs(a[:, 0] - b[:, 0]).max(), 0.1)
