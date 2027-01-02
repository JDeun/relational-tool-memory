import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_manul as m

STOP = [None, -1, -1, -1]


class TestManul(unittest.TestCase):
    def test_vote(self):
        self.assertEqual(
            m.calibration(0, 1, Q(1, 4)), {(0, -1): Q(1, 2), (0, 1): Q(1, 2)}
        )
        self.assertEqual(
            m.calibration(3, -1, Q(3, 4)),
            {
                (3, -1): Q(27, 64),
                (1, -1): Q(27, 64),
                (1, 1): Q(9, 64),
                (3, 1): Q(1, 64),
            },
        )

    def test_one_arm(self):
        paths = list(m.leaves([0, STOP, [None, 1, -1, -1]], False))
        self.assertEqual(m.replay(paths, 0, -1, 1, 2)["net"], Q(77, 128))
        self.assertEqual(m.replay(paths, 1, 1, 1, 2)["net"], Q(69, 128))
        with self.assertRaises(ValueError):
            list(m.leaves([4, STOP, STOP], False))

    def test_shared_direction(self):
        extra = [0, STOP, STOP]
        paths = list(m.leaves([4, [4, extra, STOP], [4, STOP, extra]], True))
        # Same sign twice has probability 7^2/8^2 + 1/8^2 even for a random alignment.
        row = m.weighted((Q(1, 2), m.replay(paths, 1, 1, d, 2)) for d in m.SIGNS)
        self.assertEqual(row["tests"], 2)
        self.assertEqual(row["switches"], Q(25, 32))
        self.assertEqual(row["reads"], 2 + Q(25, 32))

    def test_flipped_orientation(self):
        paths = list(m.leaves([4, STOP, [2, STOP, STOP]], True))
        for p, expected in (
            (Q(3, 4), Q(11, 16)),
            (Q(1, 2), Q(1, 2)),
            (Q(1, 4), Q(5, 16)),
        ):
            for d in m.SIGNS:
                row = m.weighted(
                    (w, m.replay(paths, 1, d, align, 0))
                    for (_, align), w in m.calibration(1, d, p).items()
                )
                self.assertEqual(row["switches"], expected)

    def test_count_choice(self):
        scores = {p: {n: Q(1, 2) for n in m.COUNTS} for p in m.P}
        scores[Q(3, 4)][1] += Q(1, 128)
        summary = m.summarize(scores, {p: Q(1, 2) for p in m.P})
        self.assertEqual(summary["3/4"]["fees"]["1/128"]["n"], 0)
        self.assertEqual(summary["1/4"]["fees"]["1/512"]["fixed_gain"], -Q(1, 512))
        self.assertEqual(summary["1/4"]["fees"]["1/512"]["n"], 0)
