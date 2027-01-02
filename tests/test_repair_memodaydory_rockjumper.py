import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rockjumper as r


class TestRockjumper(unittest.TestCase):
    def test_conditional_channels(self):
        for shared in r.SHARED:
            self.assertEqual(sum(r.agreed(shared)), Q(25, 32))
            self.assertEqual(sum(sum(row) for row in r.future(shared)), 1)
        self.assertEqual(r.MATCH["D"], (Q(43, 50), Q(77, 100)))
        self.assertEqual(r.MATCH["force"], (Q(49, 50), Q(43, 50)))

    def test_future_threshold(self):
        # In I, predicting minus on -- gains (49 - 27)/(28*64).
        self.assertEqual(Q(r.hits(1, 0), r.UNIT), Q(27, 28) + Q(11, 896))
        self.assertEqual(Q(r.hits(0, 1), r.UNIT), Q(27, 28))
        for i in (72, 73, 74):
            self.assertEqual(
                Q(r.hits(i, 11), r.UNIT),
                (i + 11) * Q(27, 28) + max(0, Q(11 * i - 73 * 11, 896)),
            )

    def test_stop(self):
        for limit in (0, 1, 2):
            result = r.compare(28, limit)
            self.assertFalse(result["strict"])
            self.assertEqual(result["both"]["first"], "stop")
            self.assertEqual(result["both"]["bought"], 0)
            self.assertEqual(result["both"]["net"], 27)

    def test_forced_two_steps_with_hand_prior(self):
        # With uniform worlds the two most favorable observations still
        # cannot cross the threshold. A paid action would be dominated.
        for action in r.ACTIONS:
            result = r.policy(28000, 2, (action,))
            self.assertEqual(result["hits"], 27000)
            self.assertEqual(result["net"], 27000)

    def test_paid_path(self):
        # At 15 forced observations only a perfect streak can flip --.
        # In a large toy horizon it pays to continue until the first miss.
        a, b = Q(49, 50), Q(43, 50)
        self.assertLess(11 * a**14, 73 * b**14)
        self.assertGreater(11 * a**15, 73 * b**15)
        bought = sum((a**k + b**k) / 2 for k in range(15))
        correct = 10**6 * (Q(27, 28) + (11 * a**15 - 73 * b**15) / 1792)
        result = r.policy(10**6, 15, ("force",))
        self.assertEqual(result["first"], "force")
        self.assertEqual(result["force"], bought)
        self.assertEqual(result["D"], 0)
        self.assertEqual(result["hits"], correct)
        self.assertEqual(result["net"], correct - bought / 16)
