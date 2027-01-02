import unittest

import numpy as np
import rtm_repair_conflictaudit_verify as v


class Audit(unittest.TestCase):
    def test_no_target(self):
        with self.assertRaisesRegex(ValueError, "leak"):
            v.audit({"peers": np.zeros((8, 14), int)}, None)

    def test_target_worlds(self):
        h = np.full((4, 3, 5, 2, 3), 0.5)
        h[2, 0, 0, 0] = 1
        h[2, 0, 0, 1] = 0
        items = np.ones((2, 32, 6))
        items[1] = 0.50
        y = v.validate(h, items, np.ones(2, bool))
        np.testing.assert_allclose(y["primary"], [0.95, 0.8, 0.8, 0.8, 0.8, 0.8])
        self.assertEqual(y["transfer"].tolist(), [True, False])
        self.assertFalse(y["internal"].any())
