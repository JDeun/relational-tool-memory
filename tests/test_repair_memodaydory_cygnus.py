import unittest

import rtm_repair_memodaydory_cygnus as m
import torch


class CygnusTest(unittest.TestCase):
    def setUp(self):
        self.freq = torch.tensor(
            [[1, 1, 0, 1, 1, 4], [3, 0, 0, 1, 3, 1], [1, 1, 1, 1, 3, 1]],
            dtype=torch.double,
        )

    def test_reflection(self):
        z, sign = m.orient(self.freq)
        r, s = m.orient(m.reflect(self.freq))
        self.assertTrue(r.equal(z))
        self.assertTrue(s.equal(sign * sign.new_tensor([-1, 1, -1, 1])))
        self.assertEqual(sign[:, 0].tolist(), [-1, 1, 0])
        self.assertTrue(m.reflect(m.reflect(self.freq)).equal(self.freq))

    def test_disjoint(self):
        for i in range(15):
            self.assertEqual(len(m.sources(i)), 42)
            self.assertFalse(m.sources(i).eq(m.y.GRID[3 * i]).all(1).any())

    def test_difference(self):
        a = torch.zeros(1, 4, dtype=torch.double)
        b = a.clone()
        b[:, 0] = 1
        self.assertEqual(m.difference(a, b, b, "F").item(), 63 / 128)
        self.assertEqual(m.difference(a, b, -b, "F").item(), -65 / 128)

    def test_ridge(self):
        labels = m.y.empirical(self.freq)
        weight = m.symridge(self.freq, labels, True)
        x = m.y.apply(self.freq / 8, weight)
        y = m.y.apply(m.reflect(self.freq) / 8, weight)
        torch.testing.assert_close(y, x * x.new_tensor([-1, 1, -1, 1]))

    def test_reject(self):
        v = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(
            m.accept(v, torch.tensor([1.0, -1.0, 0.0])).tolist(), [False, True]
        )
