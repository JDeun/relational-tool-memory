import unittest

import numpy as np
import rtm_repair_memodaydory_willowskytern as m


class Replicate(unittest.TestCase):
    def test_every_third(self):
        _R, _F, bad, clean, ids = m.cyclic(205156011, 3)
        self.assertEqual(len(ids), len(bad[::3]) * 256)
        np.testing.assert_array_equal(bad[1::3], clean[1::3])
        np.testing.assert_array_equal(bad[2::3], clean[2::3])

    def test_protected(self):
        z = 205156001
        trained = m.a.c.fit(z + 50)
        for k in (0, 2, 5, 7):
            result = m.trial(z + 100 * k, k, trained, 48)
            self.assertEqual(result["info"]["safefrozen"][3], 0)
