import unittest

import rtm_repair_memodaydory_brightcrane as c
import rtm_repair_memodaydory_silvertit as s


class Pairs(unittest.TestCase):
    def test_trace(self):
        a = c.np.array([[1, 0, 0, 1, 1, 1, 0, 0]], bool)
        b = c.np.array([[0, 1, 0, 1, 0, 0, 0, 1]], bool)
        t, p = c.trace(a, b)
        ref = s.trajectory((1, -1, 0, 0, 1, 1, 0, -1))
        c.np.testing.assert_allclose(t[:, 0].T, c.np.array(ref, float))
        c.np.testing.assert_allclose(p[:, 0, 0], [0.05, 0.05, 0.05, 0.4])
        self.assertEqual(len(c.study(371, 1, 3)[0]), 4)
