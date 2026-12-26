"""Hand checks for DAVIS on small laws."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_davis as d


class DavisTests(unittest.TestCase):
    def test_bins(self):
        self.assertEqual(d.feature(False, 0), (1, -1, -1, 1, 1))
        self.assertEqual(d.feature(True, 1), (1, 0, -1, 0, -1))
        self.assertEqual(d.feature(False, 2), (1, 1, -1, -1, 1))

    def test_toy_perfect(self):
        # Equal chance of an always-zero or always-one tool, no errors.
        law = {
            (z, e, f, y): Q(int(e == 0 and z == f == y), 2)
            for z in (0, 1)
            for e in (0, 1)
            for f in (0, 1)
            for y in (0, 1)
        }
        self.assertEqual(d.histogram(law), (0, 0, 0, 1, 0, 0))
        self.assertEqual(
            d.scores("joint", "Z 00/11", (1, 1, 1, 1, 1)), (128, 128, 128, 127)
        )
        self.assertEqual(d.events(law, "joint", "Z 00/11"), Q(127, 128))

    def test_error_branch(self):
        # Uniform independent true signs. Error sign constant per tool,
        # equiprobable across tools. Seeing E pins the parity only.
        m = (1, 0, 0, 0, 1)
        self.assertEqual(d.scores("joint", "E 00/01", m), (64, 64, 128, 63))
        self.assertEqual(d.scores("joint", "stop 00", m), (64, 32, 0, 48))
        self.assertEqual(d.scores("F", "Z 0/1", m), (64, 64, 128, 63))

    def test_ties_and_multiplicity(self):
        self.assertEqual([len(d.labels(k)) for k in d.ep.KINDS], [10, 10, 36])
        self.assertEqual(sum(w for _, _, w in d.histories(2)), 36)
        self.assertEqual(
            max(
                d.labels("joint"),
                key=lambda name: d.scores("joint", name, (1, 0, 0, 0, 0))[-1],
            ),
            "stop 00",
        )

    def test_two_toy_environments(self):
        # The previous tool identifies a perfectly faithful vs inverted sensor.
        # Both events on a given tool have identical truth.
        bins = [(0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 0, 1)]
        means = [d.mix(row, d.ROWS) for row in bins]
        values = [[d.scores("F", key, m)[-1] for key in d.labels("F")] for m in means]
        row = d.compare("F", 1, bins, means, values, 1)
        self.assertEqual(row["full"]["net"], Q(127, 128))
        self.assertEqual(row["full_minus_empirical"], 0)
