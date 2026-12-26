import unittest

import numpy as np
import torch
from rtm_repair_iodelta_layer import DeltaMemory, keys


class DeltaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7066)
        self.x = torch.randn(64, 3, 13)
        self.state = torch.randn(64, 2, 13)
        self.i = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.sign = 1 - 2 * self.i[:, 2]
        self.mem = DeltaMemory(self.x, self.state, self.i, self.sign)
        self.route = torch.tensor(self.i[:, :2])

    def test_relation(self):
        k = keys(self.x)
        other = keys(self.x[:, [1, 0, 2]])
        torch.testing.assert_close(k[:, 0], -other[:, 0])
        torch.testing.assert_close(k[:, 2], other[:, 2])

    def test_isolated(self):
        original, s = self.mem(self.x, self.state, self.route, 1)
        axis = self.mem.axis.clone()
        local = self.i[:, 0] == 4
        self.mem.replace(np.where(local, -self.sign, self.sign))
        now, t = self.mem(self.x, self.state, self.route, 4)
        torch.testing.assert_close(s[local], -t[local])
        torch.testing.assert_close(original[~local], now[~local], atol=0, rtol=0)
        torch.testing.assert_close(axis, self.mem.axis)
        self.mem.replace(self.sign)
        torch.testing.assert_close(
            original, self.mem(self.x, self.state, self.route, 5)[0]
        )
        self.assertLessEqual(
            ((original - self.state).norm(dim=-1) / self.state.norm(dim=-1)).max(),
            0.020001,
        )

    def test_invalid_update(self):
        before = self.mem.mid.clone()
        with self.assertRaises(ValueError):
            self.mem.replace(np.ones(64))
        torch.testing.assert_close(before, self.mem.mid)
        with self.assertRaises(ValueError):
            self.mem(self.x, self.state, torch.tensor(self.i), 1)

    def test_whole_control(self):
        a, s = self.mem(self.x, self.state, self.route, 1)
        b, t = self.mem(self.x, self.state, self.route, 6)
        torch.testing.assert_close(s, t)
        self.assertFalse(torch.equal(a, b))
