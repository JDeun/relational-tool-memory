import unittest

import numpy as np
import rtm_repair_memofixedref_data as p


class Constant(unittest.TestCase):
    def test_reference(self):
        a = p.report()[1]
        np.testing.assert_array_equal(a["anchor"], [0.25] * 3)
        self.assertEqual(a["rows"].shape, (1024, 5))
        np.testing.assert_array_equal(a["worlds"], np.array(list(np.ndindex(2, 2))))
