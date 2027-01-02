import unittest

import numpy as np
import rtm_repair_memosigned_score as s
from rtm_repair_memosigned_verify import verify
from test_repair_memosigned_policy import panel


class ScoreTest(unittest.TestCase):
    def test_recount(self):
        d, r = panel()
        z = s.p.policy(d, r)
        y = s.evaluate(z)
        verify(d, r, z, y)
        self.assertEqual(y["function"].shape, (2, 7, 3, 9))
        np.testing.assert_array_equal(y["routed"][:, 0], y["routed"][:, 3])

    def test_direction(self):
        z = s.p.policy(*panel())
        v = z["paths"]
        v.fill(0)
        for a, b in np.ndindex(2, 2):
            v[..., a, b, 1, 0] = 1 - 2 * a
            v[..., a, b, 2, 0] = 1 - 2 * b
            v[..., a, b, 1:, 5] = 1 - 2 * a
        y = s.compare(z)
        self.assertTrue((y["direction"][:, 0] > 0).all())
        self.assertFalse(y["direction"][:, 1].any())
        self.assertFalse(y["reduced"].any())
