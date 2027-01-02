"""Hand checks of storage, quantization and decisions."""

import unittest

import rtm_repair_memodaydory_puffin as p
import torch


class PuffinTests(unittest.TestCase):
    def test_ties_and_support(self):
        self.assertEqual(p.first_max([0.25, 0.25 + 5e-13]), 0)
        self.assertEqual(p.first_max([0.25, 0.25 + 2e-12]), 1)
        stop = [0.2, 0.3, 0.3, 0.2]
        rows = [stop, [0] * 4, stop, [0.2, 0.3, 0, 0], [0, 0, 0.3, 0.2], stop, [0] * 4]
        self.assertEqual(p.policy(rows), [2, 2, 1, 0, 1, 1, 2, 1, 0])

    def test_precision_bound(self):
        state = [1, -1, 0.1, -0.1, 0, 1]
        self.assertEqual(p.rounded(state, 7), [6 / 7, -6 / 7, 1 / 7, -1 / 7, 0, 1])
        self.assertEqual(
            p.rounded(state, 31), [30 / 31, -30 / 31, 3 / 31, -3 / 31, 0, 1]
        )

    def test_literal_recovery(self):
        p.osprey.ash.t.setup()
        stack = p.osprey.ash.t.make(7103)
        raw = torch.tensor([[0.125, 0, -0.25, -0.4, 0.6, -1]], dtype=p.osprey.DT)
        values, err = p.store(stack, raw[:, :3], raw[:, 3:])
        self.assertLessEqual(err, p.TOL)
        torch.testing.assert_close(
            torch.tensor(values, dtype=raw.dtype), raw, rtol=0, atol=p.TOL
        )
