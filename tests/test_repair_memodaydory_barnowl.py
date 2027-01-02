import unittest

import rtm_repair_memodaydory_barnowl as a


class Weight(unittest.TestCase):
    def test_symmetric(self):
        for w in (1, 2, 4):
            self.assertEqual(a.Stop((w, w), n=4).stats, a.g.Stop(2 * w, n=4).stats)

    def test_blend(self):
        self.assertEqual(a.blend((a.Q(1),), (a.Q(0),), 3), (a.Q(3, 16),))
