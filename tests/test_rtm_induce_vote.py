import unittest
from itertools import product
from math import exp, inf, nan

from rtm_induce_vote import agreement, choose, predict, weights


class VoteTests(unittest.TestCase):
    def test_agreement(self):
        self.assertEqual(agreement((), ()), 1.0)
        self.assertEqual(agreement((), (1, 2)), 0.0)
        self.assertEqual(agreement((-2, 1), (-2, 3)), 0.5)
        self.assertEqual(agreement((1, 2), (2, 1)), 0.0)
        for a, b in (((7, 8, 9), (7, 9)), ((7, 8), (0, 7, 8))):
            self.assertAlmostEqual(agreement(a, b), 2 / 3)
            self.assertAlmostEqual(agreement(b, a), 2 / 3)

    def test_actual_reply_reverses_the_leader(self):
        rows = [
            ((1, 2), (9,), (), (33,), (44,)),
            ((1, 3), (9,), (7,), (77,), (88,)),
        ]
        h = ((1, 2),)
        self.assertEqual(weights(rows, h), [1.0, exp(-4)])
        # The probe is row 2, not the first unobserved row.
        self.assertEqual(weights(rows, h, (2, (7,))), [exp(-7), 1.0])
        self.assertEqual(weights(rows, h, (2, ())), [1.0, exp(-15)])

    def test_joint_pair_mass(self):
        # A single high-weight signature loses to two supporting the same target pair.
        rows = [((0,), (8,), (8,)), ((1,), (9,), (7,)), ((2,), (9,), (7,))]
        self.assertEqual(predict(rows, [5, 3, 3]), ((9,), (7,)))
        self.assertEqual(predict(rows, [6, 3, 3]), ((8,), (8,)))

    def test_no_target_access_and_invalid_data(self):
        rows = [((0,), (1,), (2,), (3,))]
        for extra in ((0, ()), (2, ()), (3, ()), (1, 4), (), (-1, ())):
            with self.assertRaises(ValueError):
                weights(rows, ((1,),), extra)
        for probes in ([], [1, 1], [2], [3], [-1], [True], [0.1]):
            with self.assertRaises(ValueError):
                choose(rows, [1], probes)
        for w in ([], [0], [inf], [nan], [-1], [1, 1]):
            with self.assertRaises(ValueError):
                predict(rows, w)
        for malformed in ([], [((),)], [((), ()), ((), (), ())], [(1, 2)]):
            with self.assertRaises(ValueError):
                weights(malformed, ((0,),))
        with self.assertRaises(ValueError):
            weights(rows, ((0,),) * 3)

    def test_tolerance_relative_to_total(self):
        rows = [((1,), (2,), (3,), (3,)), ((1,), (8,), (7,), (3,))]
        for scale in (1e-6, 1.0, 1e6):
            self.assertEqual(choose(rows, [scale, scale * 1e-13], [0, 1]), 0)
            self.assertEqual(choose(rows, [scale, scale * 1e-11], [0, 1]), 1)
        self.assertEqual(choose(rows, [1, 1], [1, 0]), 1)

    def test_all_binary_response_and_target_assignments(self):
        # Independently enumerate each possible rule from a binary response to
        # a prediction. History row 0 distinguishes otherwise identical hypotheses.
        w = [1, 3, 4, 6]
        rules = list(product(range(2), repeat=2))

        def oracle(reply, label):
            return max(
                sum(w[i] for i in range(4) if rule[reply[i]] == label[i])
                for rule in rules
            )

        for a, b, labels in product(product(range(2), repeat=4), repeat=3):
            rows = [((i,), (a[i],), (b[i],), (), (labels[i],)) for i in range(4)]
            expected = 2 if oracle(b, labels) >= oracle(a, labels) else 1
            self.assertEqual(choose(rows, w, [2, 1]), expected)
