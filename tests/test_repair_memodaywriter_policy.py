import unittest

import numpy as np
from rtm_repair_memodaywriter_policy import freeze
from rtm_repair_memodaywriter_score import gates
from rtm_repair_memodaywriter_verify import controls


class Policy(unittest.TestCase):
    def test_frozen_controls(self):
        raw = np.arange(8 * 9 * 256, dtype=np.float32).reshape(8, 9, 16, 16)
        result = freeze(raw)
        np.testing.assert_array_equal(result[8, 0], result[9, 8])
        raw[0, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            freeze(raw)

    def test_gates(self):
        gain = np.full((2, 3, 2, 10), 8.0)
        ci = np.ones((*gain.shape, 2))
        gain[0, 0, 1, 1] = -1.1
        ci[1, 0, 0, 4, 0] = 0.0
        improve, unique = gates(gain, ci, True)
        np.testing.assert_array_equal(improve, [False, True])
        self.assertFalse(unique.any())
        self.assertFalse(gates(gain, ci, False)[0].any())

    def test_controls(self):
        r = {
            k: np.zeros(size)
            for k, size in zip(
                ("neutral", "errors", "unbound", "change", "moved", "z"),
                ((16,), (16, 9, 2), (24, 3), (9, 1), (2, 9, 1), (2, 1)),
                strict=True,
            )
        }
        self.assertTrue(controls(r))
        r["neutral"][0] = 1e-9
        self.assertFalse(controls(r))
