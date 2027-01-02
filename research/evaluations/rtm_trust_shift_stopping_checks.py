"""Validate the stopping rule by enumerating all ordered binary signal sequences."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_shift_stopping as study


class StoppingChecks(unittest.TestCase):
    def test_uninformative(self):
        row = study.case(study.F(1, 2), study.F(1, 1000))
        self.assertEqual(row["checks"], 0)
        self.assertEqual(row["total"], 0.25)
        self.assertEqual(row["copyPast"], 0.25)

    def test_trajectory(self):
        result = study.case(study.F(1, 5), study.F(1, 1000))
        rule = {
            (int(n), k, j): cmd
            for n, rows in result["reachable"].items()
            for k, j, cmd in rows
        }
        streams = np.array(list(product((0, 1), repeat=8)))
        counts = streams.sum(1)
        # A distinct row for each previous rate and orientation. Use all 65,536
        # ordered records, including suffixes never visited by a stopped policy.
        old = np.repeat([0.125, 0.375, 0.625, 0.875], 2)
        new = np.where(np.arange(8) % 2, old, 1 - old)

        def signal(bits, rates):
            return np.where(
                bits[:, None, :],
                0.2 + 0.6 * rates[None, :, None],
                0.8 - 0.6 * rates[None, :, None],
            )

        w = signal(streams, old).prod(2) / 8
        new_signals = signal(streams, new)
        paths = new_signals.prod(2)
        pred = np.zeros((9, 256))
        stops = np.zeros_like(pred)
        for k in range(9):
            active = np.ones(256, bool)
            prior = w[counts == k][0]
            for n in range(9):
                idx = np.flatnonzero(active)
                mass = prior * new_signals[idx, :, :n].prod(2)
                use = np.array(
                    [rule[n, k, j] == "stop" for j in streams[idx, :n].sum(1)],
                    dtype=bool,
                )
                pred[k, idx[use]] = (mass @ new / mass.sum(1))[use]
                stops[k, idx[use]] = n
                active[idx[use]] = False
            self.assertFalse(active.any())
        prob = w @ paths.T
        yes = (w * new) @ paths.T
        p = pred[counts]
        loss = (yes * (1 - p) ** 2 + (prob - yes) * p**2).sum()
        self.assertAlmostEqual(prob.sum(), 1)
        self.assertAlmostEqual(loss, result["brier"])
        self.assertAlmostEqual((prob * stops[counts]).sum(), result["checks"])
        self.assertAlmostEqual(loss + 0.001 * result["checks"], result["total"])
