"""Hand checks for the REDWING crossed fallback masks."""

import unittest

import rtm_repair_memodaydory_redwing as r


class FallbackMasks(unittest.TestCase):
    def test_quarter_boundary_and_tie(self):
        self.assertEqual(r.field(2, 6, 4), (0, 0, 2, 6, 2, 6))
        self.assertEqual(r.field(3, 5, 4), (1, 1, 4, 4, 4, 4))
        row = r.buckets(2, [(3, 5, 4)])[0]
        self.assertEqual(r.decode(row[0]), (3, 3, (0, 0, 0, 0)))
        self.assertEqual(r.summarize([row])[0]["allRaw"]["violations"], 0)

    def test_two_and_one_fixed_changes(self):
        for setting, name in [((2, 6, 0), "twice"), ((4, 6, 0), "once")]:
            summary, _ = r.summarize(r.buckets(2, [setting]), 2)
            self.assertEqual(summary["sameDirection"][name], 1)
            own = summary["all"]["own"]
            self.assertEqual(own["switched"], {"fixed": 1, "lost": 0})
            self.assertEqual(own["falseEdit"], {"fixed": 0, "lost": 1})

    def test_routing_alone(self):
        result, examples = r.summarize(r.buckets(2, [(3, 0, 8)]), 2)
        self.assertEqual(result["routingOnly"], 1)
        self.assertEqual(result["routingOnlyBothMaskBits"], 1)
        self.assertEqual(examples["routingOnly"]["answers"], (1, 1, 0, 0))
        for key in ("fixedClean", "fixedWrite"):
            self.assertEqual(result["withinOwnChanges"][key]["changed"], 0)

    def test_cancelling_directions(self):
        rows = r.buckets(2, [(4, 0, 8), (0, 4, 8)])
        result, examples = r.summarize(rows, 2)
        self.assertEqual(result["conditions"], 4)
        self.assertEqual(result["oppositeFixed"], 2)
        self.assertEqual(examples["oppositeFixed"]["answers"], (0, 1, 1, 0))
        self.assertEqual(result["all"]["fixedClean"]["up"], 2)
        self.assertEqual(result["all"]["fixedWrite"]["down"], 2)

    def test_weight_and_bit_order(self):
        two = [(3, 0, 8), (0, 8, 1)]
        row = next(code for code, _, pair in r.buckets(1, two) if pair == tuple(two))
        self.assertEqual(r.decode(row), (2, 0, (0, 1, 0, 1)))
        row = next(code for code, _, pair in r.buckets(3, two) if pair == tuple(two))
        self.assertEqual(r.decode(row), (2, 0, (1, 1, 0, 0)))


if __name__ == "__main__":
    unittest.main()
