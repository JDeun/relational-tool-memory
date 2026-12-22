import unittest

import numpy as np
import rtm_repair_memoeditmap_layer as p
import torch


class Writes(unittest.TestCase):
    def test_dynamic_direction(self):
        torch.manual_seed(4)
        net = p.base.Joint(4, 7, (2, 4))
        h, x, y = torch.rand(8, 4), torch.zeros(8, 2, 17), torch.tensor([-1.0, 1.0] * 4)
        x[..., 7] = 3
        x[..., 15] = -2
        m = p.Signed(net, torch.ones(10))
        a, b, z = net(h, x[..., :7], y)
        for before, after in zip((a, b, z), m(h, x, y, 1), strict=True):
            torch.testing.assert_close(before, after)
        c, d, e = m(h, x, y)
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(e[..., 3:], torch.full_like(e[..., 3:], 0.08))
        torch.testing.assert_close(m(h, x, y, 3)[2][..., 3:], -e[..., 3:])
        torch.testing.assert_close(m(h, x, -y)[1][:, 1], -d[:, 1])
        self.assertTrue(d.abs().max() > 0)

    def test_orientation(self):
        slots = np.arange(26).reshape(1, 2, 13)
        query = np.ones((1, 2, 2, 3))
        x, b = p.read(slots, query, np.array([[0, 0, 1, 0, 1]]))
        np.testing.assert_array_equal(x[0, 0, 3:], -slots[0, 0, 3:])
        np.testing.assert_array_equal(x[0, 1, 3:], slots[0, 1, 3:])
        self.assertEqual(b[0], -1)
        with self.assertRaises(ValueError):
            p.read(slots[..., :-1], query, np.zeros((1, 5), int))
