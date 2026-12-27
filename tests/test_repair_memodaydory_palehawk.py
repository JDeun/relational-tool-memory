import unittest

import rtm_repair_memodaydory_palehawk as p


class Regret(unittest.TestCase):
    def test_no_signal(self):
        z = p.study(0)
        self.assertEqual(z["uniform"]["all"][6], p.w.Q(1, 2))
        self.assertGreater(z["uniform"]["worst"], 0)
