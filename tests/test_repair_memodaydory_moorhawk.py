import unittest

import rtm_repair_memodaydory_moorhawk as m


class Policy(unittest.TestCase):
    def test_one(self):
        self.assertEqual(m.apply(0, 1, 0)[0], m.Q(17, 64))
        self.assertEqual(m.pick(m.posterior(1, ((1, 1),))), (1, 1))

    def test_stop(self):
        self.assertEqual(m.plan(m.prior(1), 0), (8, m.STOP))
