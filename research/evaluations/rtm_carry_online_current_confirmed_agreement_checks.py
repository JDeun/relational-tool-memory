"""Exercise reversible agreement attenuation and the two-step delay."""

import unittest

import numpy as np
import rtm_carry_online_current_confirmed_agreement as study


class Agreement(unittest.TestCase):
    def test_rates(self):
        steps = np.array([[1, 2, 5, 9, 11, 13, 14, 15]])
        z = np.array([[[0.1, 0.8, 0.5, 0.3, 0.05, 0.7, 0.3, 0.2]]])
        z = np.repeat(z, 2, axis=1)
        wrong = np.array([[True, False]])
        chosen = np.zeros_like(wrong, int)
        rates = study.factors(z, steps, chosen, wrong, chosen)
        np.testing.assert_array_equal(rates[1, 0, 0], 0.0)
        np.testing.assert_array_equal(rates[2, 0, 1], 0.0)
        np.testing.assert_array_equal(rates[1] + rates[2], rates[3])
        np.testing.assert_allclose(
            rates[1, 0, 1, [1, 2, 3, 4, 5, 8, 9, 11, 13, 15]],
            [0, 0, 0, 0, 0.4, 0.4, 0.2, 0, 0.6, 0.1],
        )
        np.testing.assert_array_equal(rates[4, 0, 1, 5:], 0.11)
        z[:, :, 5:] = 0.0
        other = study.factors(z, steps, chosen, wrong, chosen)
        np.testing.assert_array_equal(rates[..., :13], other[..., :13])

    def test_future_record_rejected(self):
        with self.assertRaises(AssertionError):
            study.factors(
                np.ones((1, 1, 8)),
                np.arange(8)[None],
                np.ones((1, 1), int),
                np.ones((1, 1), bool),
                np.zeros((1, 1), int),
            )


if __name__ == "__main__":
    unittest.main()
