import unittest

import numpy as np
import rtm_repair_keycluster_policy as p


class Plan(unittest.TestCase):
    def test_design(self):
        r = np.column_stack(
            (np.array(list(np.ndindex(40, 2, 2, 2))), np.zeros(320, int))
        )
        a = p.design(r)
        self.assertEqual(a["events"].shape, (32, 4))
        np.testing.assert_array_equal(a["events"][-1], [156, 157, 158, 159])
        with self.assertRaises(ValueError):
            p.design(r[::-1])
