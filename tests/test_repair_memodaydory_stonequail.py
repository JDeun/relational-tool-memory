import unittest

import rtm_repair_memodaydory_stonequail as s


class Horizon(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(s.state(0, 0), (s.Q(1, 2), s.Q(1, 2), 1))

    def test_no_budget(self):
        self.assertEqual(s.policy(0)["count"], 0)
