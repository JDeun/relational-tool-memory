import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_twins as trial


class TwinTest(unittest.TestCase):
    def test_opposite_labels(self):
        x = np.indices((17, 17, 17)).reshape(3, -1).T
        a, b = trial.laws(x, np.array([0.15, 0.49]))
        np.testing.assert_allclose(a, b[..., ::-1], atol=1e-15, rtol=0)
        self.assertGreater(np.max(abs(a - b)), 1e-6)
        for p, q in zip(*trial.PATHS, strict=True):
            self.assertEqual(
                trial.shift.unseen.pattern(p, 0), trial.shift.unseen.pattern(q, 1)
            )

    def test_information_bound(self):
        np.testing.assert_allclose(trial.bounds(np.array([0, 1]), 0.02), [0.25, 0.02])
        np.testing.assert_allclose(
            trial.bounds(np.array([0.2, 0.2]), 0.003), [0.25, 0.25]
        )
        np.testing.assert_allclose(
            trial.bounds(np.array([0.4, 0.6]), 0.015), [0.25, 0.25]
        )

    def test_both_laws_both_baselines(self):
        x = np.full((3, 3, 64, 3, 8, 3), 0.25)
        x[:, :, :, 0, 0, :2] = 0.20
        x[1, 1, 0, 2, 0, 0] = 0.20
        x[2, 0, 0, 1, 0, 1] = 0.19
        x[0, 0, 0, 0, 7, 0] = 0.19
        x[:, 2, :, 0, 0, :2] = 1.0
        flags = trial.qualify(x)
        np.testing.assert_array_equal(flags[:, 0], [[1, 0], [0, 0], [0, 0]])
        self.assertTrue(flags[:, 1:].all())
