import unittest

import numpy as np
import rtm_repair_memodaydory_ashenparrot as a


class Skip(unittest.TestCase):
    def test_signs(self):
        rng = np.random.default_rng(121799001)
        rows = tuple(rng.normal(size=(256, n)) for n in (8, 4, 8))
        obs = np.sign(rows[1])
        m = {"maps": a.fit(rows, obs)}
        np.testing.assert_array_equal(a.decode(rows, m)[3], obs)
        self.assertEqual(len(set(a.SINGLE)), 12)
