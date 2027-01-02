import unittest

import rtm_repair_memodaydory_flint as f
import torch


class TestFlint(unittest.TestCase):
    def test_sign(self):
        z = f.effects(f.j.features(torch.tensor([5])), torch.ones(40, dtype=f.u.DT))
        self.assertEqual(z[0, :, 0].tolist(), [-1, -1, 1, 0])

    def test_last(self):
        z = f.effects(
            f.j.features(torch.tensor([4, 44])), torch.arange(40, dtype=f.u.DT)
        )
        self.assertEqual(z[:, 3, 0].tolist(), [12, 20])

    def test_zero(self):
        z = f.effects(f.j.features(torch.tensor([37])), torch.zeros(40, dtype=f.u.DT))
        self.assertEqual(z.norm().item(), 0)

    def test_isolate(self):
        z = f.effects(
            f.j.features(torch.tensor([0, 44])), torch.arange(40, dtype=f.u.DT)
        )
        self.assertTrue(torch.equal(z[0, :3], z[1, :3]))
