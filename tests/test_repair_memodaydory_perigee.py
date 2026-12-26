import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_perigee as p


class ToyBook:
    """One F request predicts the MAP cause after paying for one report."""

    mass = 1

    def __init__(self):
        self.calls = 0

    def raw(self, q):
        self.calls += 1
        hit = (128, 0, 0, 127)
        miss = (0, 0, 0, -1)
        return hit + miss if q >= Q(1, 2) else miss + hit


class PerigeeTest(unittest.TestCase):
    rates = (Q(0), Q(1))
    histories = (((5, 1), (1, 5)), ((1, 5), (5, 1)))

    def test_pair_observation(self):
        self.assertEqual(p.difference(0), 530)
        self.assertEqual(p.difference(1), 674)
        # Independent causes give two independent Bernoulli(43/50) bits.
        self.assertEqual(p.difference(Q(1, 2)), 2 * 43 * 7)
        self.assertEqual(p.difference(Q(1, 16)), 539)

    def test_binomial_count(self):
        rows = list(p.weights(self.rates, 2))
        self.assertEqual(rows[1], (2 * 530 * 1970, 2 * 674 * 1826))
        self.assertEqual([sum(x) for x in zip(*rows)], [2500**2] * 2)
        self.assertEqual(list(p.weights(self.rates, 0)), [(1, 1)])

    def test_hidden_and_known(self):
        book = ToyBook()
        hidden = p.measure(book, self.histories, self.rates, 0)
        self.assertEqual(book.calls, 2)
        self.assertEqual(hidden["accuracy"], Q(1, 2))
        self.assertEqual(hidden["brier"], 0.25)
        known = p.measure(book, self.histories, self.rates, None)
        self.assertEqual(known["accuracy"], Q(5, 6))
        self.assertAlmostEqual(known["brier"], 5 / 36)
        self.assertEqual(known["net"], Q(5, 6) - Q(1, 128))

    def test_one_pair_joint_update(self):
        # A difference favors h=1, and equality favors h=0. Within a
        # rate, choosing the matching cause orientation wins 5/6 vs 1/6.
        book = ToyBook()
        row = p.evaluate(book, self.histories, self.rates, (0, 1))["rows"][1]
        self.assertEqual(book.calls, 4 + 2 + 4)
        delta = Q(674 - 530, 2500)
        self.assertEqual(row["rate_accuracy"], (1 + delta) / 2)
        self.assertEqual(row["gain"], delta / 3)
        self.assertEqual(row["extra_cost"], Q(1, 64))
        self.assertEqual(row["first_profit"], 1)

    def test_exact_recovery(self):
        self.assertEqual(p.repetitions(Q(1, 64), Q(1, 128)), (2, 3))
        self.assertEqual(p.repetitions(Q(5, 128), Q(3, 128)), (2, 2))
        self.assertEqual(p.repetitions(Q(1, 64), Q(0)), (None, None))
        self.assertEqual(p.repetitions(Q(0), Q(0)), (0, None))
