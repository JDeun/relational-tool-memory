import unittest

import rtm_repair_memodaydory_orbit as o


class OrbitTest(unittest.TestCase):
    def test_factor_orientation(self):
        self.assertEqual(o.FACTORS, ((15, 13, 1, 195), (735, 37, 49, 555)))
        self.assertEqual(o.read(o.FACTORS[1]), (16 * 49, 16 * 37))

    def test_opposite_order(self):
        # First (1,13), then a match. Swap the order for the second pair.
        a = o.Filters([0, 1])
        b = o.Filters([1, 0])
        self.assertEqual(a.replay, (16 * 28 * 49, 16 * 196 * 37))
        self.assertEqual(b.replay, (16 * 772, 16 * 604 * 13))
        self.assertNotEqual(a.replay, b.replay)

    def test_index_costs(self):
        f = o.Filters([0, 0, 0, 0])
        self.assertEqual(f.initial_cost, (12, 12, 24))
        self.assertEqual(f.flip(0), (12, 12, 16))
        self.assertEqual(f.flip(1), (12, 12, 16))
        self.assertEqual(f.flip(2), (12, 8, 16))
        self.assertEqual(f.flip(3), (12, 4, 16))

    def test_restore_cache(self):
        f = o.Filters([1, 1, 0, 1])
        old = f.snapshot()
        f.flip(2)
        new = o.Filters([1, 1, 1, 1]).snapshot()
        self.assertEqual(f.snapshot(), new)
        self.assertEqual(old[2][:2], new[2][:2])
        self.assertEqual(old[3][1], new[3][1])
        f.flip(2)
        self.assertEqual(f.snapshot(), old)
        f.flip(2)
        self.assertEqual(f.snapshot(), new)

    def test_payload(self):
        self.assertEqual(o.payload([(1, 2), (3, 4)]), 8)
        # The prefix also stores the first (16, 208) with bit lengths 5,8.
        replay, prefix, tree = o.Filters([0, 0]).storage()
        self.assertEqual(prefix, replay + 13)
        self.assertEqual(tree, o.payload([(238, 2730, 210, 38038)]))

    def test_minimal_round_trip(self):
        build, edit, before, after = o.round_trip((0, 1), 1)
        self.assertEqual(build, (4, 4, 8))
        self.assertEqual(edit, build)
        self.assertEqual(before, o.Filters([0, 1]).storage())
        self.assertEqual(after, o.Filters([0, 0]).storage())

    def test_invalid_input(self):
        for bits in ([], [1], [0, 1, 0], [0, 2]):
            with self.assertRaises(ValueError):
                o.Filters(bits)
        f = o.Filters([1, 0])
        for i in (-1, 2):
            with self.assertRaises(IndexError):
                f.flip(i)
