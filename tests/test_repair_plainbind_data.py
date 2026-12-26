import unittest

import numpy as np
import rtm_repair_plainbind_data as data


class ShortCoefficients(unittest.TestCase):
    def test_features_match(self):
        rng = np.random.default_rng(7030)
        raw = rng.standard_normal((2, 7, 4))
        raw[:, [3, 5], :2] = 0
        raw[:, 5, 3] = 0
        x = rng.standard_normal((2, 4))
        x[:, :2] = x[:, 2:3]
        new = data.short_coefficients(raw)
        outputs = (new * x[:, None]).sum(-1)
        np.testing.assert_array_equal(new[:, [3, 5, 6]], raw[:, [3, 5, 6]])
        np.testing.assert_allclose(outputs[:, 0], outputs[:, 3])
        np.testing.assert_allclose(outputs[:, 2], outputs[:, 3])
        np.testing.assert_allclose(outputs[:, 1], outputs[:, 5])
        np.testing.assert_allclose(outputs[:, 4], outputs[:, 5])

    def test_unexpected_coefficients(self):
        for raw in (
            np.ones((2, 7, 4)),
            np.zeros((2, 4, 7)),
            np.full((2, 7, 4), np.nan),
        ):
            with self.assertRaises(ValueError):
                data.short_coefficients(raw)
