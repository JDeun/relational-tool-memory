import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spectra as s


class SpectraTest(unittest.TestCase):
    def test_rank_after_skipping_zero_column(self):
        self.assertEqual(s.rank(((0, 0, 1), (0, 2, 3), (0, 4, 6))), 2)
        self.assertEqual(s.rank(((1, 2), (2, 4))), 1)
        self.assertEqual(s.rank(((0, 0), (0, 0))), 0)

    def test_mixed_cap(self):
        state = ((Q(1, 4), Q(3, 4)), (Q(3, 4), Q(1, 4)))
        u, v = (Q(1, 2),) * 2, (1, 1)
        updated = s.write(state, u, v)
        self.assertEqual(updated, ((Q(3, 4), 1), (1, Q(3, 4))))
        self.assertEqual(s.rank(s.difference(updated, state)), 2)
        self.assertEqual(s.stream(state, u, v, (1, -1)), (-Q(1, 4), Q(1, 4)))
        self.assertEqual(s.unpack(updated, s.pack(state)), state)

    def test_nonuniform_direction(self):
        state = ((0, Q(1, 2)), (1, Q(1, 4)), (Q(1, 4), 0))
        u, v = (1, Q(1, 2), Q(1, 4)), (Q(1, 2), 1)
        q = (2, 1, -4)
        self.assertEqual(s.stream(state, u, v, q), (Q(1, 2), Q(7, 4)))
        self.assertEqual(s.read(s.write(state, u, v), q), s.stream(state, u, v, q))

    def test_indistinguishable_saturation(self):
        outputs = set()
        codes = set()
        for a in range(4, 9):
            for b in range(4, 9):
                state = ((Q(a, 8), Q(b, 8), Q(1, 8)),)
                updated = s.write(state, (Q(1, 2),), (1, 1, 1))
                outputs.add(updated)
                codes.add(s.pack(state))
                self.assertEqual(s.unpack(updated, s.pack(state)), state)
        self.assertEqual(outputs, {((1, 1, Q(5, 8)),)})
        self.assertEqual(codes, set(range(25)))
        self.assertEqual(s.collisions(updated, (Q(1, 2),), (1, 1, 1))["bits"], 5)

    def test_no_saturation(self):
        state = ((Q(1, 8), 0),)
        u, v = (Q(1, 2),), (1, 1)
        capped = s.write(state, u, v)
        self.assertEqual(
            s.collisions(capped, u, v), {"saturated": 0, "preimages": 1, "bits": 0}
        )
        self.assertEqual(s.unpack(capped, 0), state)
        with self.assertRaises(ValueError):
            s.unpack(capped, 1)
        with self.assertRaises(ValueError):
            s.pack(((Q(2, 3),),))
