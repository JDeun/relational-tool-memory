import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_outcome as t


class OutcomeTest(unittest.TestCase):
    def test_only_target(self):
        with patch.object(t, "N", 3):
            log = []

            def get(i, action):
                log.append((i, action))
                return i % 2

            np.testing.assert_array_equal(t.outcomes(get), [0, 1, 0])
            self.assertEqual(log, [(i, "target") for i in range(3)])
            with self.assertRaises(ValueError):
                t.outcomes(lambda i, a: -1)

    def test_native_audit(self):
        with (
            patch.object(t, "N", 1),
            patch.object(
                t.tool, "_settings", return_value=(1, 1, 0, True, True, False)
            ),
        ):
            h = np.array([[1, 1, 0, 0, 0]])
            z = np.array([[0, 0]])
            np.testing.assert_array_equal(
                t.verify_targets(np.array([0]), h, z), [[1, 1, 0]]
            )
            with self.assertRaises(ValueError):
                t.verify_targets(np.array([1]), h, z)
            with self.assertRaises(ValueError):
                t.verify_targets(np.array([0]), h, z + 1)
