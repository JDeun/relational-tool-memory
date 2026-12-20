import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_score as s
from test_confirmation_source_gate_layer import independent_fit


class TestGateScore(unittest.TestCase):
    def test_adam_replay_uses_each_batch(self):
        rng = np.random.default_rng(574200)
        x = 10 * rng.normal(size=(122, 32))
        y = rng.uniform(size=len(x))
        order = rng.integers(len(x), size=(96, 64))
        w, h = s.adam(x, y, order)
        a, b = independent_fit(x, y, order)
        np.testing.assert_allclose(w, a, atol=1e-12, rtol=0)
        np.testing.assert_allclose(h, b, atol=1e-12, rtol=0)
        self.assertGreater(h[:, 1].max(), 1)
        self.assertGreater(np.max(abs(w - s.adam(x, y, order[::-1])[0])), 0.001)

    def test_write_decoder(self):
        rng = np.random.default_rng(574201)
        x = rng.uniform(-1, 1, (14, 2, 8))
        enc = rng.normal(size=(3, 2, 9, 8))
        decoded = s.encode(x, enc)
        for i in range(3):
            z = []
            for j in range(2):
                f = np.column_stack([x[:, j], np.ones(len(x))])
                z.append(0.15 * np.tanh(f @ enc[i, j]))
                np.testing.assert_allclose(
                    decoded[:, i, :, j], z[-1], atol=1e-13, rtol=0
                )
            np.testing.assert_allclose(
                s.direct(decoded)[:, i, :8], z[0] * z[1] * 100, atol=1e-13, rtol=0
            )

    def test_nominal_conditions(self):
        self.assertEqual(s.metrics.ARMS[:14], s.model.ARMS)
        self.assertTrue(
            {"directBoth", "mainBoth", "lag", "baseline", "recent"}.issubset(
                set(s.metrics.REQUIRED)
            )
        )
        self.assertEqual(len(s.metrics.REQUIRED), 13)
