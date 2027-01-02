import unittest

import rtm_repair_memodaydory_thornowl as t


class Same(unittest.TestCase):
    def test_order(self):
        for v in t.study():
            self.assertEqual(len(v), 8)
            self.assertEqual(v["ABB"][:2], v["BAA"][:2])

    def test_adaptive(self):
        self.assertEqual(t.policies(t.CASES[0])["AAB"][0], t.Q(433, 625))
