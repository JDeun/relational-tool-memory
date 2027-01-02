import unittest

import rtm_repair_memodaydory_mountainwren as s


class Shared(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(sum(s.mix(())), 32 * 16)
        self.assertEqual(s.decisions(s.mix(()))[0], (1, 1))

    def test_both(self):
        seq = next(s.logs())
        for c in s.TYPES:
            self.assertEqual(s.block(seq, c, 7), s.brute(seq, c, 7))
