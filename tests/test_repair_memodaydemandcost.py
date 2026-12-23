"""Mechanics of optional inspection in a real compact policy table."""

import unittest

import numpy as np
import rtm_repair_memodaydemandcost_measure as d


class DemandCost(unittest.TestCase):
    def test_controlled_order(self):
        seq = d.schedule()
        self.assertEqual(seq.shape, (64, 4, 64, 4))
        expected = np.broadcast_to(np.arange(4), seq.shape)
        np.testing.assert_array_equal(np.sort(seq, axis=-1), expected)
        np.testing.assert_array_equal(
            np.sort(seq.reshape(-1, 4, 4), axis=1),
            np.broadcast_to(np.arange(4)[:, None], (4096, 4, 4)),
        )

    def test_rounded_ties_and_visited_ranks(self):
        table = d.ninth.table.read(9128)
        plan = d.ninth.read(9134)
        gain = np.zeros_like(d.demand.read(9162)["gain"])
        gain[:, :, 3] = 0.5
        gain[np.arange(256)[:, None], table["ranks"], 3] = 10
        wt = np.ones(32)
        packed, stop = d.build(table, plan, gain, wt, 3)
        self.assertTrue((stop == -1).all())
        self.assertEqual(sum(a.nbytes for a in packed), 2459)
        gain[:, :, 3] += 0.000001
        _, selected = d.build(table, plan, gain, wt, 3)
        _, weighted = d.build(table, plan, gain, wt, 1)
        np.testing.assert_array_equal(selected, weighted)
        for i, r in enumerate(selected):
            self.assertEqual(r, min(set(range(32)) - set(table["ranks"][i])))
        with self.assertRaises(ValueError):
            d.build(table, plan, gain, wt, 4)

    def test_packed_answers(self):
        t = d.ninth.table.read(9128)
        plan = d.ninth.read(9134)
        gain = d.demand.read(9162)["gain"]
        wt = np.array([4.5] * 4 + [0.5] * 28)
        for a in range(4):
            policy, ranks = d.build(t, plan, gain, wt, a)
            self.assertEqual(sum(x.nbytes for x in policy), 2459 if a else 1179)
            p = t["posterior"]
            if a:
                p = np.where(
                    ranks[:, None, None] < 0,
                    p[:, None, :],
                    plan["after"][np.arange(256), ranks.clip(min=0)],
                )
            else:
                p = p[:, None, :]
            np.testing.assert_array_equal(
                np.unpackbits(policy[-1], axis=-1), np.round(p, 12) > 0.5
            )
