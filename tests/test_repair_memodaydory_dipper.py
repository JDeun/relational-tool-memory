"""Small hand-computable forecast diagnostics."""

import unittest

import rtm_repair_memodaydory_dipper as dipper


class DipperTests(unittest.TestCase):
    def setUp(self):
        self.stop = [0.5, 0.5, 0, 0]
        self.flat = [0.125] * 4
        self.rows = [
            self.stop,
            [0.5, 0, 0, 0],
            [0, 0.5, 0, 0],
            self.flat,
            self.flat,
            self.stop,
            [0] * 4,
        ]

    def test_copy_overrides_only_gain_at_choice(self):
        d = dipper.diagnostics(self.rows, [0, 0.125, 0], 1)
        self.assertEqual(d["ports"]["D"]["raw_bias"], 0.5)
        self.assertEqual(d["ports"]["D"]["bias"], 0)
        self.assertEqual(d["ports"]["V"]["negative"], 1)
        self.assertEqual(d["ports"]["V"]["tv"], 0.5)
        self.assertEqual(d["best_bias"], -0.125)
        self.assertEqual(d["false_skip"], 1)
        self.assertEqual(d["false_call"], 0)

    def test_weighted_rates_and_port_means(self):
        free = dipper.diagnostics(self.rows, [0] * 3, 0)
        linked = dipper.diagnostics(self.rows, [0] * 3, 1)
        mean = dipper.average([(1, free), (3, linked)])
        self.assertEqual(mean["false_call"], 0.25)
        self.assertEqual(mean["best_mae"], 0.125)
        self.assertAlmostEqual(mean["negative"], 1 / 3)
        self.assertAlmostEqual(mean["tv"], 1 / 6)
        self.assertAlmostEqual(mean["bias"], -0.125 / 3)
        self.assertAlmostEqual(mean["mae"], 0.125)
        self.assertAlmostEqual(mean["raw_mae"], 0.25)

    def test_cost_tie_and_rounding(self):
        cost = 1 / 64
        e = cost + 1e-13
        minus = [0.25 + e / 2, 0.25 - e / 2, 0, 0]
        plus = [minus[1], minus[0], 0, 0]
        rows = [self.stop] + [minus, plus] * 3
        d = dipper.diagnostics(rows, [cost] * 3, 0)
        self.assertEqual(d["best_mae"], 0)
        self.assertEqual(d["false_call"], 0)
        self.assertEqual(d["ports"]["K"]["tv"], 0)

    def test_reject_separately_normalized_signs(self):
        self.rows[1:3] = [self.stop, self.stop]
        with self.assertRaises(ValueError):
            dipper.diagnostics(self.rows, [0] * 3, 0)
