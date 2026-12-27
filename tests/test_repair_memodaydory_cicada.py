import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cicada as c


class Filter(unittest.TestCase):
    def test_emission(self):
        for g in c.SIGNS:
            self.assertEqual(sum(c.emit(z, g) for z in c.RESPONSES), 1)
            self.assertEqual(c.emit(None, g), 1)

    def test_joint_paths(self):
        self.assertEqual(c.joint([], Q(1)), {-1: Q(1, 2), 1: Q(1, 2)})
        self.assertEqual(sum(c.joint([1], Q(0)).values()), Q(1, 4))

    def test_shared_normalizer(self):
        rates = (Q(0), Q(1))
        pairs = c.mass_filter([1, 1], rates)
        self.assertEqual(pairs, [(Q(5, 8), Q(1, 2)), (Q(3, 8), Q(0))])
        self.assertEqual(pairs, c.exhaustive([1, 1], rates))

    def test_skipped_clock(self):
        rates = (Q(1, 4),)
        self.assertEqual(c.mass_filter([1, None], rates), [(Q(1), Q(1, 8))])
        self.assertEqual(c.mass_filter([1, None], rates), c.mass_filter([1, 0], rates))

    def test_independent_groups(self):
        for selective in (True, False):
            result = c.survey(Q(1, 2), selective)
            self.assertEqual(result["correlation"], "0")
            self.assertEqual(result["naive_flip"], "1/2")

    def test_pair_mass(self):
        result = c.survey(Q(0), False)
        self.assertEqual(result["third_check"], "1")
        self.assertEqual(result["adjacent_nonzero"], "1/4")
