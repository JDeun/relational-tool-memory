import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate as m


class TrustSource(unittest.TestCase):
    def test_no_evaluation_or_latent_supervision(self):
        parent = json.loads(m.source.ref.DEST.read_text())
        a = m.training(parent)
        stripped = {
            "stable": {
                str(n): {
                    "counts": [
                        {"rows": [{"labelMass": r["labelMass"]} for r in c["rows"]]}
                        for c in parent["stable"][str(n)]["counts"]
                    ]
                }
                for n in m.source.TRAIN
            }
        }
        b = m.training(stripped)
        np.testing.assert_array_equal(a, b)
        k, n = m.base.K[m.TRAIN], m.base.N[m.TRAIN]
        np.testing.assert_allclose(
            m.gate.response(b[1], True),
            k * np.log(9.0) - n * np.log(5.0),
            atol=1e-8,
            rtol=0,
        )

    def test_before_is_blind_to_future(self):
        rng = np.random.default_rng(5612)
        x = rng.normal(size=(3, m.base.run.N, 4, 8, 6))
        x[:, :, 0, 1::2] = x[:, :, 0, ::2]
        z = m.initial(x)
        x[:, :, 1:] = 1e4
        x[:, m.base.D == 1] = 1e6
        np.testing.assert_array_equal(z, m.initial(x))
        np.testing.assert_array_equal(z[:, m.base.N == 0], 0.0)
        x[:, 0, 0, 1] = 100
        with self.assertRaises(AssertionError):
            m.initial(x)

    def test_gate_and_saturation(self):
        h = {"logodds": False, "coef": [1.0], "rms": 1.0}
        u = m.gate.accuracy(np.array([[2.0], [0.0], [-2.0]]), 0.25, h)
        np.testing.assert_allclose(u, [0.8, 0.7, 0.6])
        y = m.forecast(u)
        np.testing.assert_array_equal(y[:, 1], y[:, 3])
        np.testing.assert_array_equal(y[0, 1, [1, 2, 5, 6]], 0.5)
        with self.assertRaises(ValueError):
            m.gate.response(np.array([0.5, 0.9]), True)

    def test_unpenalized_intercept_absent(self):
        h = m.gate.fit(
            np.zeros((2, 4)), np.array([0.5, 0.5]), np.array([0.86, 0.84]), True
        )
        self.assertEqual(h["rms"], 1.0)
        self.assertEqual(m.gate.accuracy(np.ones(4), 0.0, h), 0.7)
