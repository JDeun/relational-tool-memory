"""Synthetic controls for selective readout after ledger intervention."""

import unittest

import numpy as np
from rtm_repair_memodayfocuspair_data import edges, labels
from rtm_repair_memodaygradegate_transfer import ticks, transfer

eq = np.testing.assert_array_equal


class GradedLedger(unittest.TestCase):
    def setUp(self):
        self.index = edges(53)
        expected = labels(self.index).reshape(16, 16, 2)
        self.scores = np.zeros((2, 10, 9, 16, 16))
        self.scores[:, :, 0] = expected[..., 1] * 2 - 1
        self.scores[:, :, 8] = expected[..., 0] * 2 - 1
        old = np.tile([1, -1], (3, 16))
        shape = (3, 2, 4, 4)
        prob = np.zeros((*shape, 32))
        prob[:, 1, ::2] = 1
        prob[:, 1, 1::2, 0] = 1
        self.bank = {
            "old": old,
            "truth": np.stack((old, -old), axis=1),
            "site": np.broadcast_to(np.arange(8), (*shape, 8)),
            "reply": np.ones((*shape, 8), np.int8),
            "ledger": np.zeros((*shape, 8), np.int8),
            "prob": prob,
        }
        self.hooks = np.ones(2, bool)

    def run_transfer(self):
        return transfer(self.scores, self.index, self.bank, self.hooks)

    def test_paired_gain_and_old_only(self):
        r = self.run_transfer()
        eq(r["hits"].shape, (2, 4, 10, 3, 2, 4))
        eq(r["context"].shape, (2, 4, 10, 3, 16))
        eq(r["hits"][:, 0, 0], 512)
        eq(r["hits"][:, 3, 0, :, 1], np.broadcast_to([512, 256, 512, 256], (2, 3, 4)))
        eq(r["context"][:, 0, 0], 32)
        eq(r["context"][:, 3, 0], 24)
        eq(r["mean"][:, 0, 9], 384)
        eq(r["gain"][:, :9], 128)
        eq(r["ci"][:, :9], 128)
        eq(r["gain"][:, 9], 0)
        eq(r["transferred"][:, :9], True)
        eq(r["transferred"][:, 9], False)
        self.bank["truth"] *= -1
        eq(self.run_transfer()["tick"], r["tick"])

    def test_branch_validity_and_rollback(self):
        self.hooks[1] = False
        eq(self.run_transfer()["transferred"][:, 0], [True, False])
        self.bank["ledger"][0, 0, 3, 0, 7] = 1
        r = self.run_transfer()
        self.assertFalse(r["restored"])
        eq(r["transferred"], False)

    def test_ties_and_invalid_probabilities(self):
        p = self.bank["prob"]
        p[0] = 1 / 16
        p[1] = 3 / 16
        eq(ticks(self.bank["old"], p)[:2, 0, 0, 0, :2], [[8, 0], [6, 2]])
        p[1, 1, 1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            self.run_transfer()
