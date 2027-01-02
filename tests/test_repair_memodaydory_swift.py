"""Tiny frozen policy examples, without any truth fields."""

import unittest

import rtm_repair_memodaydory_swift as swift


class SwiftTests(unittest.TestCase):
    def setUp(self):
        self.row = [2, 3, 0, 1, 2, 3, 0, 2, 1]

    def test_only_one_requested_sign(self):
        reads = []

        def read(port):
            reads.append(port)
            return -1

        self.assertEqual(swift.predict(self.row, "stop", read), "000")
        self.assertEqual(reads, [])
        self.assertEqual(swift.predict(self.row, "adaptive", read), "2-3")
        self.assertEqual(reads, [2])
        self.assertEqual(swift.predict(self.row, "force", read), "3-2")
        self.assertEqual(reads, [2, 3])

    def test_fixed_branches(self):
        for regime, negative, positive in (
            ("D", "1-1", "1+2"),
            ("V", "2-3", "2+0"),
            ("K", "3-2", "3+1"),
        ):
            self.assertEqual(swift.predict(self.row, regime, lambda _: -1), negative)
            self.assertEqual(swift.predict(self.row, regime, lambda _: 1), positive)

    def test_lookup_uses_link_without_truth(self):
        table = [self.row] * 64
        table[1] = [1, 2, 3, 0, 1, 2, 1, 2, 3]
        kite = [{"device": 8, "seed": 2, "conditions": {"1/4": {"mid": table}}}]
        sample = {"events": [[-1] * 5 + [0, 1, 1, -1], [-1] * 5 + [1, -1, 1, 1]]}
        loon = [{"device": 8, "seed": 9, "conditions": {"1/4": sample}}]
        output = swift.run(kite, loon)[0]
        self.assertEqual(output["seed"], 9)
        self.assertEqual(output["conditions"]["1/4"]["adaptive"]["mid"], "2+01-0")
        self.assertEqual(output["conditions"]["1/4"]["stop"]["mid"], "000003")
