import unittest

import numpy as np
import rtm_repair_memodaydory_granitecovechat as e
import torch


class Feedback(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.seed = 250966001

    def test_classes(self):
        for board, scout, s in e.release(self.seed, 4, 7):
            s.first("same", True)
            s.second("same", 1)
            for q in board.final:
                values = {}
                for mode in (0, 1):
                    for order in (0, 1):
                        k = e.class_bit(q, mode, order)
                        stamp = e.z.Clock.run(q, (order, mode))
                        self.assertEqual(values.setdefault(k, stamp), stamp)
                self.assertEqual(len(set(values.values())), 2)
            for q in board.options:
                for i in (0, 1):
                    mid, _ = e.m.path(q, i)
                    self.assertEqual(
                        e.polarity(q), int(mid.utcoffset() > q.local.utcoffset())
                    )

    def test_training(self):
        counts = e.m.train(self.seed, e.z.Clock)
        data = e.samples(self.seed, counts)
        weights = torch.tensor([-0.2, 0.8], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(e.loss, (data, weights, True)))
        rates = [e.fit(data, b) for b in (True, False)]
        for k in range(8):
            row = e.validate(self.seed, k, counts, *rates)
            self.assertEqual(row["diag"]["revision"], 3)
            self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])
            self.assertTrue(np.isfinite(rates).all())
