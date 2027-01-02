"""Hand checks for unlabelled reader calibration."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_canastero as m


class TestCanastero(unittest.TestCase):
    def test_emissions(self):
        ab, _, first = m.training("I")
        self.assertEqual(ab[1, 1], Q(25, 64))
        self.assertEqual(ab[1, -1], Q(7, 64))
        self.assertEqual(first["agree"], Q(43, 64))
        self.assertEqual(first["contradict"], Q(7, 64))
        other, _, second = m.training("II")
        self.assertEqual(ab, other)
        self.assertEqual(second["contradict"], Q(23, 128))
        self.assertEqual(second["split"], Q(14, 64))

    def test_negative_event(self):
        self.assertEqual(m.target("I"), {1: Q(27, 1792), -1: Q(49, 1792)})
        self.assertEqual(m.target("II"), {1: Q(189, 1792), -1: Q(43, 1792)})

    def test_world_and_answer_ties(self):
        self.assertEqual(m.decision(1, 1), (0, False))
        self.assertEqual(m.decision(73, 11), (0, False))
        self.assertEqual(m.decision(74, 11), (0, True))
        self.assertEqual(m.decision(1, 2), (1, False))

    def test_two_events(self):
        bins = tuple(m.training(w)[2] for w in m.WORLDS)
        row = m.evaluate(2, bins)
        # Even two unanimous events cannot justify a negative answer.
        self.assertEqual(row["mixed"]["negative"], 0)
        self.assertEqual(row["mixed"]["accuracy"], Q(27 + 189, 76 + 232))
        # With two events any contradiction identifies II, otherwise choose I.
        self.assertEqual(row["I"]["identified"], Q(57, 64) ** 2)
        self.assertEqual(row["II"]["identified"], 1 - Q(105, 128) ** 2)
