import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_policy as policy


class TestDurationMask(unittest.TestCase):
    def test_mask_keeps_context_without_mutating_inputs(self):
        x = np.arange(32.0).reshape(2, 2, 8)
        z = policy.blank(x)
        self.assertFalse(np.shares_memory(x, z))
        np.testing.assert_array_equal(z[:, 0, :4], 0)
        np.testing.assert_array_equal(z[:, 0, 4:], x[:, 0, 4:])
        np.testing.assert_array_equal(z[:, 1], x[:, 1])

    def test_predictions_ignore_only_durations(self):
        rng = np.random.default_rng(5733)
        shapes = [(3, 16), (3,), (12, 16), (12,), (3, 12), (3,)]
        names = sum(policy.direct._FIELDS, ())
        p = {k: rng.normal(size=(3, *s)) for k, s in zip(names, shapes, strict=True)}
        x = rng.uniform(-1, 1, (13, 2, 8))
        base = policy.fallback(p, x)
        x[:, 0, :4] *= -1
        np.testing.assert_array_equal(base, policy.fallback(p, x))
        x[:, 0, 4:] *= -1
        self.assertGreater(np.max(abs(base - policy.fallback(p, x))), 0)

    def test_refuse_missing_decision(self):
        with patch.object(policy, "LOCK", None), self.assertRaises(ValueError):
            policy.evaluate()
