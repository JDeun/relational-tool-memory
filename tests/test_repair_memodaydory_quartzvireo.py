import unittest

import numpy as np
import rtm_repair_memodaydory_quartzvireo as r


class Check(unittest.TestCase):
    def test_tv(self):
        self.assertEqual(r.exact()[4][-1], 0.75**4)
        for i in range(4):
            a = r.P[-2:] @ r.channel(i)
            np.testing.assert_allclose(a[0], a[1])

    def test_count(self):
        self.assertEqual(r.trial(101599001, 2).shape, (2, 3, 22))
