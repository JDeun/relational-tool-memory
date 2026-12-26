import unittest

import rtm_repair_memodaydory_umbra as u
import torch


class Examples(unittest.TestCase):
    def test_order(self):
        x = u.bits()
        self.assertEqual(x[129].tolist(), [1, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(x[64].tolist(), [0, 1, 0, 0, 0, 0, 0, 0])

    def test_aggregate(self):
        x = u.bits()[[1, 1, 128]]
        counts, target = u.collapse(x, torch.tensor([[1, 1], [0, 1], [0, 0]]))
        self.assertEqual((int(counts[1]), int(counts[128])), (2, 1))
        self.assertEqual(float(target[1]), 0.75)

    def test_evidence(self):
        x = u.bits()[[1, 128]]
        t = torch.zeros(40, dtype=u.DT)
        t[36] = 1
        a = u.sequence(x, t)
        self.assertAlmostEqual(float(a[0, 0]), 0.7615941559557649)
        self.assertEqual(float(a[1, 0]), 0.0)

    def test_rank(self):
        state = torch.ones(2, 4, dtype=u.DT)
        t = torch.arange(69, dtype=u.DT)
        w = u.delta(state, t)
        self.assertEqual(w.shape, (2, 4, 3, 2))
        self.assertEqual(int(torch.linalg.matrix_rank(w).sum()), 8)

    def test_no_effect(self):
        x = u.bits()[[1, 128]]
        t = torch.arange(69, dtype=u.DT) / 100
        a = u.infer(u.context(12, x), x, t, "remove", True)
        self.assertEqual(float(a[0].abs().max()), 0.0)
        self.assertEqual(float(a[-1][0]), float(a[-1][1]))

    def test_baselines(self):
        x = u.bits()[[0, 255]]
        for key in ("linear", "quadratic", "nonlinear"):
            y = u.baseline(x, torch.zeros(u.MODELS[key], dtype=u.DT), key)
            self.assertEqual(y.tolist(), [0.5, 0.5])
