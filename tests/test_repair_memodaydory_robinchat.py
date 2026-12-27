import unittest

import rtm_repair_memodaydory_robinchat as b


class Risk(unittest.TestCase):
    def test_empty(self):
        self.assertTrue(all(t["abstain"] == 1 and not t["checks"] for t in b.study(0)))

    def test_initial(self):
        self.assertEqual(b.evaluate(3, 7, 3, 1)["error"], b.Q(1, 32))
