import unittest

import torch
from rtm_repair_memotopic_layer import Memory


class MemoryPaths(unittest.TestCase):
    def test_swap(self):
        net = Memory(12)
        x = torch.ones(3, 14)
        x[:, 6] = -1
        y = x.clone()
        y[:, 4:8] = x[:, [6, 7, 4, 5]]
        y[:, 8:] = -x[:, 8:]
        torch.testing.assert_close(net(x), net(y))
        self.assertTrue((net.relation(x) > 0).all())
        u = x.clone()
        u[:, 8:] = 0
        torch.testing.assert_close(net.relation(u), torch.zeros(3))
        torch.testing.assert_close(net(x, "joint"), net(u, "joint"))
        torch.testing.assert_close(net(x), net(x, "joint") + net(x, "individual"))
        net(x).square().sum().backward()
        self.assertTrue(net.router.grad.abs().sum() > 0)
