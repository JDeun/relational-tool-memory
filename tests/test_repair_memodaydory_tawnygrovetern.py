import unittest

import rtm_repair_memodaydory_tawnygrovetern as j


class Range(unittest.TestCase):
    def test_equal(self):
        model = j.a.c.fit(181956001)
        for k in range(8):
            q = j.trial(181956101 + k, k, model, 0.27, 64)
            self.assertEqual(q["info"]["reweight"][-2:], [0, 0])

    def test_crossing(self):
        u = j.np.ones(2) * 0.8
        x = j.np.tile([0.52, 0.48, 0, 0, 0], (2, 1))
        r = j.np.full((3, 3, 2), 0.6)
        self.assertTrue(j.verify(r, [(x, x, 1)], 0.01, u).all())
        self.assertFalse(j.verify(r, [(x, x, 1)], 0.5, u).any())
