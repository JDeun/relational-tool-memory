import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_validity_penalty as m


class ValidityPenalty(unittest.TestCase):
    def test_singular_duplicate_and_intercept(self):
        x = np.column_stack([np.arange(8.0), np.arange(8.0), np.ones(8)])
        w = np.arange(8.0) / 28
        y = np.arange(8.0) / 8
        for head in m.ridge.fit(x, w, y, m.PENALTIES):
            np.testing.assert_allclose(head["singular"], [1.0, 0.0, 0.0], atol=1e-14)
            self.assertAlmostEqual(head["shrink"][0], 1 / (1 + head["penalty"]))
            p = m.ridge.predict(x, head)
            np.testing.assert_allclose(
                p, w @ y + (y - w @ y) / (1 + head["penalty"]), atol=1e-12
            )
            self.assertLess(head["stationarity"], 1e-8)

    def test_constant_response_and_validation(self):
        x = np.ones((4, 9))
        w = np.full(4, 0.25)
        y = np.array([0, 0, 0, 1.0])
        h = next(m.ridge.fit(x, w, y, [1e-8]))
        np.testing.assert_allclose(m.ridge.predict(x, h), 0.25)
        self.assertEqual(h["scale"], 1.0)
        for weights, penalty in (
            (w * 2, 1.0),
            (w, 0.0),
            (np.array([-1.0, 1.0, 1.0, 0.0]), 1.0),
        ):
            with self.assertRaises(ValueError):
                next(m.ridge.fit(x, weights, y, [penalty]))

    def test_grid_uses_training_laws_and_clean_stages(self):
        rng = np.random.default_rng(5604)
        x = rng.normal(size=(4, 4, 3, 16, 8))
        w = rng.dirichlet(np.ones(16), 4)
        y = rng.integers(2, size=16)
        models = list(m.fit_grid(x, w, y))
        x[2:] = 0
        x[:, 2:] = 0
        w[2:] = 0
        self.assertEqual(models, list(m.fit_grid(x, w, y)))
