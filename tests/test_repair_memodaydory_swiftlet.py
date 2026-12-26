import unittest

import rtm_repair_memodaydory_swiftlet as s
import torch


class Forced(unittest.TestCase):
    def test_no_access(self):
        words, dev, y = s.draw(358411, 4, 0.5)
        self.assertEqual(dev.ask(torch.zeros_like(y)).tolist(), [0] * 4)
        self.assertFalse(hasattr(dev, "truth"))
        self.assertEqual(words.shape, (4, 10))

    def test_negative(self):
        _, dev, y = s.draw(358412, 2, 0.5)
        with self.assertRaises(ValueError):
            dev.ask(y * 3)

    def test_expansion(self):
        m = torch.tensor([[0.5, -0.25]], dtype=s.DT)
        z = torch.tensor([[0.0, 0.75]], dtype=s.DT)
        state = torch.ones(1, 4, 3, 2, dtype=s.DT)
        after = s.evolve(m, z, state)
        torch.testing.assert_close(after, torch.tensor([[0.375, 0.1875]], dtype=s.DT))
        self.assertTrue(bool((state == 1).all()))

    def test_no_check_on_agree(self):
        path = torch.tensor([[[1.0, -1.0], [0.75, 0.75]]], dtype=s.DT)
        z = torch.tensor([[0.75, 0]], dtype=s.DT)
        _, value = s.readout(path, z, 0.75, 0.5)
        self.assertEqual(value.argmax(1).item(), 0)
        self.assertEqual(value[0, 0].item(), 0.875)

    def test_partial_info(self):
        prev = torch.tensor([[0.75, 0.75]], dtype=s.DT)
        z = torch.tensor([[0.0, 0.75]], dtype=s.DT)
        path = torch.stack([prev, s.evolve(prev, z)], 1)
        _, v = s.readout(path, z, 0.75, 5 / 8)
        self.assertEqual(v.tolist(), [[73 / 128, 19 / 32 - 1 / 64, 41 / 64 - 1 / 64]])

    def test_cost(self):
        x = torch.tensor([[1, 12], [1, 13]])
        y = torch.tensor([1, -1])
        p = {"adaptive": (torch.tensor([0, 1]), y), "clone": (torch.tensor([2, 2]), -y)}
        g = s.grade(x, y, p)
        self.assertEqual(g["metrics"]["clone"]["units"], 129)
