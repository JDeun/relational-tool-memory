import unittest

import rtm_repair_memodaydory_silverprinia as s


class Pair(unittest.TestCase):
    def test_cover(self):
        self.assertEqual([k for i in s.indices(4) for k in (i, i + 1)], list(range(4)))
        with self.assertRaises(AssertionError):
            s.indices(3)

    def test_paths(self):
        a = s.paths()
        self.assertEqual(len(a), 12)
        self.assertTrue(all(len(set(t)) == 3 for t in a))
        self.assertTrue(all(set(k) == set(range(23, 35)) for k in zip(*a, strict=True)))

    def test_carry(self):
        self.assertEqual(s.fit.CODES, ("eh", "he"))
        self.assertEqual(s.base.split.PAIRS[1:3], ("eh", "he"))
