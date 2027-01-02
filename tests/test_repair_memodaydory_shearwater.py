"""Small hand calculations of SHEARWATER's three search orders."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_shearwater as s


class ProbeOrder(unittest.TestCase):
    def test_response_changes_B_distribution(self):
        branches = s.tables(4, 2, 1, (1, 1, 1))[-1]
        low, high = s.details(branches["B"], 1)
        self.assertEqual(low["posteriorB"], (Q(7, 12), Q(1, 3), Q(1, 12)))
        self.assertEqual(high["posteriorB"], low["posteriorB"][::-1])
        self.assertEqual(high["answerWithoutRead"], 1)
        self.assertEqual(high["answersIfRead"], (0, 1, 1))
        self.assertEqual(high["netReadGain"], Q(1, 24) - Q(1, 64))
        for action in ("source", "A"):
            for row in s.details(branches[action], 1):
                self.assertEqual(row["posteriorB"], (Q(1, 3),) * 3)

    def test_paying_only_after_positive_source(self):
        # A is known zero. After a positive signal, P(B source)=15/16.
        # Reading helps only when b=1, for a conditional gain of 7/24.
        row = s.evaluate(4, 0, 1, (1, 1, 1), 8)
        probe = row["probeFirst"]
        self.assertEqual(probe["action"], "source")
        self.assertEqual(probe["readByReply"], (False, True))
        self.assertEqual(probe["expectedActions"], Q(3, 2))
        self.assertEqual(probe["value"], Q(157, 192))
        self.assertEqual(row["neverRead"]["value"], Q(3, 4))
        self.assertEqual(row["readFirst"]["actionsByB"], ("skip", "skip", "source"))
        self.assertEqual(row["readFirst"]["value"], Q(49, 64))
        self.assertEqual(row["margin"], Q(5, 96))
        self.assertTrue(row["conditional"])

    def test_reversed_probe(self):
        row = s.evaluate(4, 0, 15, (1, 1, 1), 8)
        probe = row["probeFirst"]
        self.assertEqual(probe["readByReply"], (True, False))
        self.assertEqual(probe["value"], Q(157, 192))
        first, second = s.witness(row)["replyDetails"]
        self.assertEqual(first["netReadGain"], Q(1, 6))
        self.assertEqual(second["netReadGain"], -Q(1, 8))

    def test_equal_command_checks_and_free_read(self):
        row = s.evaluate(4, 2, 1, (1, 1, 1), 0)
        self.assertEqual(row["neverRead"]["action"], "A")
        self.assertEqual(row["neverRead"]["value"], Q(43, 64))
        self.assertEqual(row["readFirst"]["actionsByB"], ("skip", "A", "skip"))
        self.assertGreaterEqual(row["readFirst"]["value"], row["probeFirst"]["value"])

    def test_skip_on_equal_net(self):
        self.assertEqual(
            s.optimal({"skip": 48, "source": 49, "A": 49, "B": 49}, 64), "skip"
        )
        rows = ((1, 0), (0, 32), (0, 31))
        self.assertEqual(s.after_probe(((rows, s.pooled(rows)),), 1), (63, 0, (False,)))


if __name__ == "__main__":
    unittest.main()
