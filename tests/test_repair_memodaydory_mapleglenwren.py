import unittest

import numpy as np
import rtm_repair_memodaydory_mapleglenwren as d
import torch


class Early(unittest.TestCase):
    def setUp(self):
        self.seed = 250766001
        torch.set_num_threads(1)

    def test_certificate(self):
        for board, _, _ in d.z.release(self.seed, 4, 3):
            for p in (
                np.full(8, 0.125),
                np.array([0.45, 0.15, 0.15, 0.1, 0.05, 0.05, 0.05, 0.0]),
                np.array([0.31, 0.005, 0.32, 0.005, 0.17, 0.01, 0.17, 0.01]),
            ):
                for cutoff in (None, 0.45):
                    guess, n = d.execute(board, p, cutoff)
                    self.assertEqual(guess, d.external_read(board, p, cutoff))
                    self.assertTrue(1 <= n <= 8)

    def test_grad(self):
        counts = d.m.train(self.seed, d.z.Clock)
        data = tuple(
            torch.tensor(x[:, None], dtype=torch.float64)
            for x in d.collect(self.seed, 0, 7, counts)
        )
        params = [
            torch.tensor(w, dtype=torch.float64, requires_grad=True)
            for w in d.init(self.seed)
        ]
        g = torch.autograd.grad(d.forward(data, params, True)[0], params)[1]

        def at(e):
            p = [v.detach().clone() for v in params]
            p[1][2, 3] += e
            return d.forward(data, p, True)[0].item()

        self.assertAlmostEqual(g[2, 3].item(), (at(1e-5) - at(-1e-5)) / 2e-5, places=7)

    def test_active(self):
        counts = d.m.train(self.seed, d.z.Clock)
        data = d.samples(self.seed, counts)
        self.assertEqual(data[0].shape[:2], (24, 32))
        nets = [d.fit(data, d.init(self.seed), flag) for flag in (True, False)]
        for k in range(8):
            row = d.validate(self.seed, k, counts, *nets)
            self.assertEqual(row["diag"]["revision"], 3)
            self.assertLessEqual(row["diag"]["read"], row["diag"]["exact"])
