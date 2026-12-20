import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_predictions as m


class BlindPredictions(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0, 4, 4, 0, 0, 1, 1, 1], [1, 16, 0, 1, 0, 1, 0, 0]])

    def test_exact(self):
        expected = []
        for d, n, k, e, r, q, a, _ in self.x:
            # Enumerate the two historical types and the two current types.
            weights = []
            for target in (e, 1 - e):
                z = 0.0
                for old, b in enumerate((0.5, 0.9)):
                    for now, c in enumerate((0.5, 0.9)):
                        w = (
                            (1 - 0.25 * d if old == now else 0.25 * d)
                            * b**k
                            * (1 - b) ** (n - k)
                        )
                        z += (
                            w
                            * (0.8 if r == target else 0.2)
                            * (c if q ^ a == target else 1 - c)
                        )
                weights.append(z)
            expected.append(weights[0] / sum(weights))
        np.testing.assert_allclose(m.exact(self.x)[:, 0], expected, rtol=0, atol=1e-14)

    def test_index(self):
        out = m.index(self.x, self.x[::-1, :3])
        np.testing.assert_array_equal(out, [[1, 0], [0, 2], [0, 5], [1, 5], [0, 5]])
        self.x[0, 2] = 9
        with self.assertRaises(ValueError):
            m.index(self.x, self.x[:, :3])

    def test_prediction_replay(self):
        out, err = m.forecasts(self.x)
        for name in m.MODELS:
            y = out[name]
            self.assertEqual(y["hidden"].shape, (2, 15))
            self.assertLess(err[name], 1e-12)
            np.testing.assert_array_equal(y["hidden"], y["restored"])
            np.testing.assert_array_equal(y["hidden"][1], y["uncorrected"][1])
            np.testing.assert_array_equal(y["wrong"][0], y["uncorrected"][0])
            np.testing.assert_array_equal(y["first"][:, 0], [0.8, 0.2])
