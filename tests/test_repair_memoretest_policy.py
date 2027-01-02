import unittest

import numpy as np
import rtm_repair_memoretest_policy as p


class TestPaths(unittest.TestCase):
    def test_separate(self):
        import rtm_repair_memocaution_policy as first

        rates, c, a, b = p.simulate()
        r, s, _u, v = first.simulate()
        np.testing.assert_array_equal(rates[:21], r)
        np.testing.assert_array_equal(c[:21], s)
        self.assertEqual(b.shape, (49, 512, 64, 2))
        self.assertEqual(a.shape, (49, 512, 2))
        self.assertFalse(np.array_equal(v, b[:21, :256]))
        np.testing.assert_array_equal(rates[21::7], [0.05, 0.15, 0.3, 0.4])

    def test_changed_world(self):
        _, _, a, b = p.simulate()
        self.assertTrue(
            np.all(
                (b[::7, ..., 0] ^ b[::7, ..., 1])
                == (a[::7, :, 0] ^ a[::7, :, 1])[..., None]
            )
        )
        self.assertEqual(p.CUTS[3], 5 / 8)
