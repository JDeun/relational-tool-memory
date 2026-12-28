import unittest

import rtm_repair_memodaydory_lightjacana as q


class Signs(unittest.TestCase):
    def test_rational(self):
        self.assertEqual(q.exact(q.Q(1, 2)), ["1/16", "17/32", "1/32"])
        self.assertEqual(q.lost(), 0.25)

    def test_tensor(self):
        self.assertLess(q.trial(101199001), 1e-10)
