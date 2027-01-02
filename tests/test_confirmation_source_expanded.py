import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_expanded as trial


class ExpandedTest(unittest.TestCase):
    def test_only_training_labels_affect_weights(self):
        rng = np.random.default_rng(6123)
        grid = np.indices((33, 9, 9)).reshape(3, -1).T
        v = {"grid": grid}
        for i in range(3):
            states = rng.normal(size=(6, len(grid), 8))
            v[f"states_{i}"] = states
            v[f"audit_{i}_ids"] = np.arange(32)
            for tag in trial.heads.REPLAY:
                v[f"audit_{i}_{tag}States"] = states[:1, :32]
        ref = rng.uniform(0.05, 0.95, size=(3, 7, len(grid)))
        counts = np.ones((3, len(grid)), int)
        counts[:, 200:] = 0
        first, p, replay = trial.new_heads(v, counts, ref)
        np.testing.assert_array_equal(p[:, 5:], ref[:, 5:])
        np.testing.assert_allclose(p[:, 0, :32], replay[:, 0], atol=1e-12, rtol=0)
        ref[:, 6, 200:] = 0.99
        ref[:, :6] = 0.1
        second, p2, _ = trial.new_heads(v, counts, ref)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(p[:, :5], p2[:, :5])
        self.assertEqual(first.shape, (3, 5, 9))
