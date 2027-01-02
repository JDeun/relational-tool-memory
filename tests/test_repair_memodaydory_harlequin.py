import unittest

import rtm_repair_memodaydory_harlequin as h
import torch


class Features(unittest.TestCase):
    def test_all_ranks(self):
        values = torch.tensor([5, 0, 1, 1, 2, 3, 2, 4])
        order = h.order(values)
        self.assertEqual(order.tolist(), [1, 2, 3, 4, 6, 5])
        for r in h.RANKS:
            self.assertEqual(len(order[:r]), r)

    def test_ignore_distractors(self):
        x = torch.tensor([[31] + [3] * 15 + [0] * 18])
        self.assertEqual(h.counts(x)[0, 3], 15)
        self.assertEqual(h.counts(x)[0, 0], 0)

    def test_signs(self):
        z = torch.zeros((1, 12), dtype=h.DT)
        z[0, [0, 3, 6, 8]] = 1
        self.assertEqual(h.support(z).tolist(), [[[-1, 1], [0, -1], [-1, 0]]])

    def test_equivalent_sum(self):
        updates = torch.arange(36, dtype=h.DT).reshape(12, 3)
        words = torch.tensor([[15] + [0, 2, 7] * 5 + [9] * 18])
        self.assertTrue(
            torch.equal(h.sequential(words, updates), h.counts(words) @ updates)
        )

    def test_training_fixture(self):
        words = torch.tensor([[22] + [1, 1, 1, 2, 2, 5, 5, 5, 6, 6, 9, 9, 9, 10, 10]])
        c = h.odds(h.Data(words, torch.ones((1, 3), dtype=h.DT)))
        self.assertGreater(float(c[0]), 0)
        self.assertLess(float(c[1]), 0)

    def test_independent_axes(self):
        u = torch.eye(3, dtype=h.DT).repeat_interleave(4, 0)
        u *= torch.tensor([-1.0, 1.0, 1.0, -1.0]).repeat(3)[:, None]
        z = h.interpret(h.Fit(u, torch.eye(3, dtype=h.DT), torch.zeros(3), []))
        self.assertEqual(z["cross_max"], 0.0)
        self.assertEqual(z["oriented"], 6)

    def test_delta(self):
        y = torch.tensor([[1, -1, 1]])
        z = h.compare(y, torch.tensor([[1, 1, -1]]), y)
        self.assertEqual(z["fix"], 2)
        self.assertEqual(z["loss"], 0)
