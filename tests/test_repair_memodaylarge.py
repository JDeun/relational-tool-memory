"""Frozen real WAL transcript versus the scalable replay, plus synthetic controls."""

import unittest

import numpy as np
import rtm_repair_memodaylarge_data as d
import rtm_repair_memodaylarge_score as s
from rtm_repair_memodaylarge_exact import expected
from rtm_repair_memodaylarge_trace import _waves

eq = np.testing.assert_array_equal


class ReplicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = d.prev.table.read(9128)
        cls.plan = d.prev.read(9134)

    def test_existing_sqlite_path_and_hits(self):
        raw = d.replay(self.table, self.plan, 9135000, 16)
        old = d.prev.read(9135)
        eq(raw["code"], old["code"])
        eq(raw["order"], old["order"])
        eq(raw["extra"], old["extra"][..., 1])
        eq(np.unpackbits(raw["changes"], axis=-1), old["change"])
        miss = old["decision"] != old["change"][..., None, :]
        eq(raw["by_site"], miss.sum(2))
        eq(raw["errors"], d.prev.read(9136)["errors"])

    def test_independent_expectation_and_mass(self):
        v = expected(self.table, self.plan)
        eq(v[:, :, 2], v[:, :, 0] + v[:, :, 1] / 2)
        eq(v[:, :4, 1], np.tile([0, 1, 1, 1], (3, 1)))
        np.testing.assert_allclose(
            v.mean(0).T, d.prev.read(9136)["prior"], rtol=0, atol=1e-10
        )

    def test_future_leak(self):
        ranks = self.table["ranks"].copy()
        ranks[1, 3:5] = ranks[1, 4:2:-1]
        with self.assertRaises(ValueError):
            _waves(self.table | {"ranks": ranks})

    def test_reversal_exchanges_right_and_wrong(self):
        clean = np.tile(np.array([[0], [16], [5]]), (1, 32))
        wrong = np.array([[0] * 32, [64] * 32, [32] * 32], np.uint8)
        eq(s.actions(wrong, clean), [[0, 512, 160], [512, 0, 352], [256, 256, 256]])

    def test_queried_rank_rejected(self):
        choices = self.plan["choice"].copy()
        choices[1, 2] = self.table["ranks"][1, 0]
        with self.assertRaises(ValueError):
            expected(self.table, self.plan | {"choice": choices})
