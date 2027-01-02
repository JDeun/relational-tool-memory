import unittest
from fractions import Fraction as Q

from rtm_repair_memodaydory_clam import ACTIONS, SIGNS, branches, diagnostic, scaled


def fraction_tree(h, p, adaptive):
    if h == 0:
        return Q()
    value = Q()
    for x in SIGNS:
        opts = []
        for a, v in ACTIONS:
            l, r = (Q(23 + v * a**d * (2 + a * x), 32) for d in (0, 1))
            hit = p * l + (1 - p) * r
            future = hit * fraction_tree(h - 1, p * l / hit, adaptive)
            future += (1 - hit) * fraction_tree(
                h - 1, p * (1 - l) / (1 - hit), adaptive
            )
            opts.append((hit, hit + future))
        value += max(opts, key=lambda o: o[int(adaptive)])[1] / 2
    return value


class Posterior(unittest.TestCase):
    def test_no_information(self):
        hit, miss = branches((7, 3), 1, (1, -1))
        self.assertEqual(hit, (140, 60))
        self.assertEqual(miss, (84, 36))

    def test_conditioning(self):
        self.assertEqual(branches((2, 5), -1, (-1, 1)), ((52, 100), (12, 60)))

    def test_tie(self):
        row = diagnostic(1, (2, 1), -1)
        self.assertEqual(row["optimal"], "++")
        self.assertEqual(row["optimal_ties"], ["++", "-+"])

    def test_primitive_masses(self):
        self.assertEqual(scaled(2, (10, 15)), tuple(5 * x for x in scaled(2, (2, 3))))

    def test_fraction_tree(self):
        for p in (Q(2, 5), Q(13, 20)):
            d, g = scaled(2, (p.numerator, p.denominator - p.numerator))
            self.assertEqual(Q(d, p.denominator * 64**2), fraction_tree(2, p, True))
            self.assertEqual(Q(g, p.denominator * 64**2), fraction_tree(2, p, False))
