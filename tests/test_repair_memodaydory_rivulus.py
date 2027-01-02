import unittest

import rtm_repair_memodaydory_rivulus as r


class Test(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(
            r.sign_test([0, 0]), {"wins": 0, "losses": 0, "ties": 2, "two_sided": "1"}
        )

    def test_examples(self):
        self.assertEqual(r.sign_test([2, 0, 4, 1])["two_sided"], "1/4")
        self.assertEqual(r.sign_test([1, -1])["two_sided"], "1")
        self.assertEqual(r.sign_test([-1] * 5 + [2])["two_sided"], "7/32")
