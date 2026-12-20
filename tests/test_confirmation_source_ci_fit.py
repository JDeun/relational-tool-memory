import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_fit as m


class TestFit(unittest.TestCase):
    def test_mismatched_training_fails_first(self):
        with (
            patch.object(m.source.prev, "verify", side_effect=ValueError("changed")),
            patch.object(m.direct, "fit") as fit,
        ):
            with self.assertRaises(ValueError):
                m.report()
            fit.assert_not_called()

    def test_control_sizing(self):
        x = np.zeros((65, 2, 8))
        y = np.zeros(65, int)
        with patch.object(m.direct, "STEPS", 1):
            v = m.direct.fit(x, y)
        np.testing.assert_array_equal(v["parameters"], [51, 243])
        for i, seed in enumerate(m.direct.BATCH_SEEDS):
            q = np.random.Generator(np.random.PCG64(seed)).integers(65, size=(1, 64))
            np.testing.assert_array_equal(v["order"][i], q)
