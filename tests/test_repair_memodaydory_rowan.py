import unittest
from fractions import Fraction
from random import Random
from unittest.mock import patch

import rtm_repair_memodaydory_rowan as rw

DEVICE = 1742199
SEED = 1744399


class Rowan(unittest.TestCase):
    def test_r_and_order(self):
        hw = rw.maple.wiring(DEVICE)
        for q in (Fraction(0), Fraction(1)):
            rng = Random(SEED)
            row = rw.event(rng, hw, q)
            self.assertEqual(row[0], 2 * int(q) - 1)
            self.assertEqual(len(row), 10)
            self.assertLessEqual(set(row), {-1, 1})

    def test_disjoint_draws(self):
        hw = rw.maple.wiring(DEVICE)
        q = Fraction(1, 8)
        result = rw.block(Random(SEED), hw, q)
        self.assertEqual(result["q"], "1/8")
        self.assertEqual(len(result["calibration"]), 15)
        self.assertEqual(len(result["test"]), 32)
        rng = Random(SEED)
        self.assertEqual(
            result["calibration"] + result["test"],
            [rw.event(rng, hw, q) for _ in range(47)],
        )

    def test_changing_check_port_preserves_events(self):
        a = rw.panel(DEVICE, SEED, 0, 1)
        b = rw.panel(DEVICE, SEED, 3, 1)
        self.assertEqual(a["blocks"], b["blocks"])
        self.assertEqual([z["q"] for z in a["blocks"]], ["1/8", "1/2", "7/8"])
        self.assertEqual((a["port"], b["port"]), (0, 3))

    def test_order_without_policy_access(self):
        with (
            patch.object(rw.maple, "SEEDS", (4, 8)),
            patch.object(rw, "SEEDS", (31, 32)),
            patch.object(rw, "panel", side_effect=lambda *args: args),
        ):
            self.assertEqual(
                rw.run([{"device": 8, "port": 2}, {"device": 4, "port": 0}]),
                [(4, 31, 0), (8, 32, 2)],
            )
            with self.assertRaises(ValueError):
                rw.run([{"device": 8, "port": 0}] * 2)

    def test_invalid_port(self):
        with self.assertRaises(ValueError):
            rw.panel(DEVICE, SEED, 4, 1)
