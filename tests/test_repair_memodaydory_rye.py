import unittest

import rtm_repair_memodaydory_rye as rye


class RyeTests(unittest.TestCase):
    relation = (0x8000, 0xFFFF, 0x7F80)

    def round_trip(self, state):
        words = rye.pack(state, self.relation)
        self.assertEqual(rye.unpack(words), (tuple(state), self.relation))
        self.assertEqual(rye._split(rye._join(words[:4]) >> 3, 3), self.relation)
        return words

    def test_same_exponent(self):
        state = [0x8000, 0, 1, 127] * 6
        words = self.round_trip(state)
        self.assertEqual(
            (len(words), rye.mode(words), rye.used_bits(words)), (24, 1, 275)
        )
        self.assertEqual(rye.exceptions(words), 0)

    def test_one_escape_including_nan_payload(self):
        state = [0x7FC5, 0x8000, 0x0001] + [0] * 21
        words = self.round_trip(state)
        self.assertEqual(
            (rye.mode(words), rye.exceptions(words), rye.used_bits(words)), (1, 1, 283)
        )

    def test_raw_fallback(self):
        words = self.round_trip([(10 * i) << 7 for i in range(24)])
        self.assertEqual(
            (len(words), rye.mode(words), rye.used_bits(words)), (28, 0, 435)
        )

    def test_minimum_and_tie_break(self):
        exps = [120, 121, 122, 123, 125, 128] * 4
        best = min(
            (251 + 24 * w + 8 * sum(not 0 <= e - b < 2**w - 1 for e in exps), w, b)
            for w in range(1, 6)
            for b in range(256)
        )
        self.assertEqual(rye._best(exps), best)
        self.assertEqual(rye._best([0] * 21 + [1] * 3), (299, 1, 0))

    def test_invalid(self):
        self.assertRaises(ValueError, rye.pack, [0] * 23, self.relation)
        self.assertRaises(ValueError, rye.pack, [0] * 24, [1, 2, 65536])
        self.assertRaises(ValueError, rye.unpack, [6] * 24)
        self.assertRaises(ValueError, rye.unpack, [0] * 24)
        self.assertRaises(ValueError, rye.unpack, [65535] * 24)
        self.assertRaises(ValueError, rye.unpack, [0] * 27 + [32768])
