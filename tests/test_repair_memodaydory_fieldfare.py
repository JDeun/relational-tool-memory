import unittest

import rtm_repair_memodaydory_fieldfare as f
import torch


def tensor(x):
    return torch.tensor(x, dtype=torch.float64)


class Hand(unittest.TestCase):
    def setUp(self):
        self.base = tensor([[2, 4], [6, 8]])
        self.a = tensor([1, 0])
        self.b = tensor([0, 1])

    def test_two_innovations(self):
        s = f.start(self.base).update(self.a, tensor([0, 0]), self.b, tensor([4, 4]))
        self.assertEqual(s.storage(), 8)
        self.assertTrue(torch.equal(s.base, tensor([[1, 2], [6, 8]])))
        self.assertTrue(torch.equal(s.read(self.a), tensor([2, 4])))
        self.assertTrue(torch.equal(s.read(self.b), tensor([5, 6])))
        t = s.update(self.a, tensor([2, 2]))
        self.assertEqual(t.storage(), s.storage())
        self.assertTrue(torch.equal(t.read(self.a), tensor([2, 3])))

    def test_decay_ratio_requires_new_term(self):
        s = f.start(self.base).decay(7 / 8)
        self.assertAlmostEqual(s.c, 8 / 9)
        self.assertEqual(s.storage(), 1)
        s = s.update(self.b, tensor([2, 4]))
        self.assertEqual(s.storage(), 5)
        torch.testing.assert_close(s.read(self.b), tensor([3.625, 5.5]))
        t = s.decay(f.DECAY).update(self.a, tensor([4, 4]))
        self.assertEqual(t.storage(), 9)
        torch.testing.assert_close(t.read(self.b), f.DECAY * tensor([3.625, 5.5]))

    def test_value_only_and_shared_decay(self):
        initial = f.start(self.base)
        self.assertEqual(initial.storage(), 0)
        s = initial.update(self.a, self.b, w=self.a)
        self.assertEqual(s.storage(), 4)
        torch.testing.assert_close(s.read(self.a), tensor([1.5, 2]))
        torch.testing.assert_close(
            s.decay(f.DECAY).read(self.a), f.DECAY * tensor([1.5, 2])
        )
        self.assertTrue(torch.equal(initial.base, self.base))

    def test_rank_threshold_absolute(self):
        self.assertEqual(f.rank(torch.diag(tensor([1e10, 2e-9, 0.5e-9]))), 2)
