"""Small hand cases only. No registered calibration sweep."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_gunwale as g


class Gunwale(unittest.TestCase):
    def test_missing_group(self):
        self.assertEqual(g.learned(0, F(4, 5)), (1, 0, 0))
        self.assertEqual(g.action(1, 0), 2)
        with self.assertRaises(ValueError):
            g.action(2, 3)

    def test_ties(self):
        # Posterior mean 17/64 ties keep and signal; 47/64 ties reverse and signal.
        self.assertEqual(g.action(62, 16), 0)
        self.assertEqual(g.action(62, 46), 1)
        self.assertEqual(g.action(62, 17), 2)

    def test_two_labels(self):
        self.assertEqual(g.learned(2, F(1, 2)), (F(1, 4), F(1, 4), F(1, 2)))
        self.assertEqual(g.learned(2, F(1, 3)), (F(4, 9), F(1, 9), F(4, 9)))
        self.assertEqual(g.learned(2, F(1)), (0, 1, 0))

    def test_sensor_charged_only_when_used(self):
        keep = (F(1), F(0), F(0))
        signal = (F(0), F(0), F(1))
        outcome = g.evaluate(signal, keep, F(1, 8))
        self.assertEqual(outcome.requests, F(1, 2))
        self.assertEqual(outcome.net, F(103, 128))
        self.assertEqual(outcome.regret, 0)
        self.assertEqual(outcome.net + g.COST * outcome.requests, F(13, 16))

    def test_mixture(self):
        mix = (F(1, 2), F(0), F(1, 2))
        outcome = g.evaluate(mix, mix, F(3, 8))
        self.assertEqual(outcome.net, F(87, 128))
        self.assertEqual(outcome.regret, F(7, 128))
        self.assertEqual(outcome.requests, F(1, 2))
