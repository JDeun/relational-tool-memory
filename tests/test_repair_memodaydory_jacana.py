import unittest

import rtm_repair_memodaydory_jacana as j


class Check(unittest.TestCase):
    def test_forced(self):
        for t in j.S:
            for y in j.S:
                self.assertEqual(
                    sum(j.probability(a, b, y, t, 1) for a, b in j.PAIRS), 1
                )

    def test_start(self):
        for k, r, a, z in j.all_rows(1):
            self.assertFalse(r)
            self.assertEqual(z["none"], z["prior"])
            self.assertEqual(z, j.compact(k, r, a))

    def test_tie(self):
        self.assertEqual(j.choose(dict.fromkeys(j.ACTIONS, j.Q(1, 2))), "none")

    def test_reset(self):
        self.assertEqual(j.compact(0, True, True)["none"], j.Q(7, 8))

    def test_known(self):
        self.assertEqual(j.compact(1, True, False, j.Q(1))["prior"], j.Q(7, 8))

    def test_count(self):
        self.assertEqual(j.audit(2)["n"], 16)
