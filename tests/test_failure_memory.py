import unittest

import numpy as np
import torch
from failure_memory import Router, expansion, inputs, online


class FailureMemoryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(478301001)
        self.past = np.zeros((3, 24, 7), int)
        self.past[:, :, 4] = np.arange(24) % 3
        self.past[:, 1::3, 1] = 1
        self.q = np.zeros((3, 4), int)
        self.x, self.k, self.c = inputs(self.past, self.q)

    def test_scan_equivalence(self):
        eta = torch.tensor([0.03125, 0.86], dtype=torch.float64, requires_grad=True)
        left = online(self.k.double(), self.c.double(), eta)
        right = expansion(self.k.double(), self.c.double(), eta)
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-12)

        def grad(y):
            return torch.autograd.grad(y.square().sum(), eta)[0]

        torch.testing.assert_close(grad(left), grad(right), atol=1e-10, rtol=1e-10)

    def test_causal_read(self):
        eta = torch.tensor([0.35, 0.72])
        h = online(self.k, self.c, eta)
        self.c[:, 9, :] = 0
        other = online(self.k, self.c, eta)
        self.assertTrue(torch.equal(h[:, :, :10], other[:, :, :10]))
        self.assertGreater((h[:, :, 10:] - other[:, :, 10:]).abs().max().item(), 0)
        self.assertEqual(h[:, :, 0].abs().max().item(), 0)

    def test_independent_worlds(self):
        for arch in ("pool", "gru"):
            net = Router(arch)
            before, _ = net(self.x, self.k, self.c)
            self.assertFalse(torch.equal(before, net(self.x, self.k, self.c, "off")[0]))
            altered = self.x.clone()
            altered[1] = 0
            after, _ = net(altered, self.k, self.c)
            torch.testing.assert_close(before[[0, 2]], after[[0, 2]], atol=0, rtol=0)
            before[:, 0].sum().backward()
            self.assertTrue((net.speed.grad.abs() > 0).all())
