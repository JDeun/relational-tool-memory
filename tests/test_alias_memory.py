import unittest

import numpy as np
import torch
from alias_bayes import posterior_mixture
from alias_memory import Binding
from alias_replica import replica


class Assignment(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(482301011)
        self.net = Binding()
        self.rng = np.random.default_rng(482301012)

    def events(self, n):
        mat = self.rng.integers(0, 2, size=(12, 5, n, n))
        ii, jj, kk = np.where(mat.sum(-1) == 0)
        mat[ii, jj, kk, kk] = 1
        return mat[:, :3], mat[:, 3:]

    def test_independent(self):
        for n in (4, 5):
            o, r = self.events(n)
            for mode in ("inside", "reverse", "off", "late"):
                p = self.net.predict(o, r, mode)
                np.testing.assert_allclose(
                    p, replica(o, r, self.net.dump(), mode), atol=2e-13, rtol=0
                )
                np.testing.assert_allclose(
                    p,
                    self.net.predict(o[:, ::-1].copy(), r[:, ::-1].copy(), mode),
                    atol=2e-13,
                    rtol=0,
                )
            self.assertGreater(
                np.max(
                    np.abs(
                        self.net.predict(o, r, "inside") - self.net.predict(o, r, "off")
                    )
                ),
                1e-5,
            )

    def test_exact_reduction(self):
        self.net.out.weight.data.zero_()
        for n in (4, 5):
            o, r = self.events(n)
            p = posterior_mixture(o, r, [[0.5, 0.06, 0.65], [0.5, 0.38, 0.15]])
            np.testing.assert_allclose(
                p, self.net.predict(o, r, "inside"), atol=2e-13, rtol=0
            )

    def test_read_gradient(self):
        o, r = self.events(4)
        scores = self.net(torch.tensor(o).double(), torch.tensor(r).double(), "inside")
        scores.log_softmax(1)[:, 0].sum().backward()
        self.assertGreater(self.net.read.weight.grad.norm().item(), 1e-7)
        self.assertGreater(abs(self.net.sharp.grad.item()), 1e-7)
