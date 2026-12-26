"""Synthetic checks of the R9512 transcript certificate."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodayledger_verify as audit


class LedgerAudit(unittest.TestCase):
    def test_last_action(self):
        self.assertEqual(audit.last_rank([0] * 7, 0), 7)
        self.assertEqual(audit.last_rank([0, 0, 1, 1, 1, 1, 0], 0), 2)
        self.assertEqual(audit.last_rank([0, 0, 1, 1, 1, 1, 0], 1), 0)

    def test_tie_and_transfer(self):
        bits = (1, 1, 0, 0, 0, 0, 0, 1)
        total, p = audit.path(bits, 3)
        self.assertEqual(2 * p[0], total)
        self.assertEqual(Fraction(p[2], total), Fraction(3, 158))
        self.assertEqual(Fraction(p[9], total), Fraction(13, 64))
        total, p = audit.path(bits, 0)
        self.assertEqual(p[0], total)
        self.assertGreater(2 * p[1], total)
        total, p = audit.path((*bits[:7], 0), 0)
        self.assertEqual(p[0], 0)
        self.assertLess(2 * p[1], total)

    def test_replay_and_tampering(self):
        bank = {
            k: np.ones(shape, np.int8)
            for k, shape in (
                ("old", (1, 32)),
                ("truth", (1, 2, 32)),
                ("cache", (1, 2, 2, 2, 32)),
            )
        }
        bank["order"] = np.arange(32)[None]
        shape = (1, 2, 4, 4)
        table = np.empty((4, 256, 32))
        for arm in range(4):
            n, p = audit.path((0,) * 8, arm)
            table[arm, 0] = [x / n for x in p]
        raw = {
            "site": np.broadcast_to(np.arange(8), (*shape, 8)).copy(),
            "reply": np.ones((*shape, 8), np.int8),
            "ledger": np.zeros((*shape, 8), np.int8),
            "prob": np.broadcast_to(table[:, 0], (*shape, 32)),
        }
        raw["ledger"][..., :3, 7] = 1
        raw["site"][..., 1, 7] = 0
        audit.replay(bank, raw, table)
        for key, value in raw.items():
            bad = {**raw, key: value.copy()}
            bad[key][..., 0] += 1
            with self.assertRaises(AssertionError):
                audit.replay(bank, bad, table)

    def test_invalid_mass(self):
        # Force a corrupted first branch and confirm normalization fails.
        from unittest.mock import patch

        original = audit.path

        def corrupt(bits, arm):
            mass, flips = original(bits, arm)
            return mass + 1, flips

        with patch.object(audit, "path", corrupt), self.assertRaises(AssertionError):
            audit.enumerate_paths()
