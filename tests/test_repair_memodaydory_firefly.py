import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_firefly as f


class Revision(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(f.leaf(Q(1, 4), 0), (1, 0, 0, Q(1, 2)))
        self.assertNotEqual(f.leaf(Q(1, 4), 0), f.I)

    def test_actions_are_not_evidence(self):
        self.assertEqual(
            f.bias(0, f.Entry("audit", None)), f.bias(0, f.Entry("skip", None))
        )
        with self.assertRaises(ValueError):
            f.bias(1, f.Entry("skip", 1))

    def test_product_order(self):
        self.assertEqual(f.multiply((1, 2, 0, 1), (1, 0, 3, 1)), (7, 2, 3, 1))

    def test_decision_boundary(self):
        self.assertEqual(f.optional(Q(1, 2)), "check")
        self.assertEqual(f.optional(Q(15, 16)), "skip")
        self.assertEqual(f.optional(Q(1, 16)), "skip")

    def test_no_read_after_gap(self):
        result = f.revised_policy((f.Entry("audit", None), f.Entry("skip", None)))
        self.assertEqual(result["status"], "defer")
        self.assertIsNone(result["decision"])

    def test_interior_edit(self):
        log = [f.Entry("audit", 1), f.Entry("check", -1), f.Entry("audit", 1)]
        trees = [f.build(rate, log) for rate in f.RATES]
        for val in (None, 1, -1):
            log[1] = f.Entry("check", val)
            for rate, tree in zip(f.RATES, trees, strict=True):
                self.assertEqual(f.replace(tree, rate, 1, log[1]), 2)
                self.assertEqual(tree, f.build(rate, log))
            self.assertEqual(f.from_trees(trees), f.replay(log))
