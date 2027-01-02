import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memointent_run as p
import torch


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(4, 6)

    def forward(self, input_ids, **kwargs):
        h = torch.nn.functional.one_hot(input_ids, 4).float().cumsum(1)
        return SimpleNamespace(logits=self.lm_head(self.block(h)[:, -1:]))


class Context(unittest.TestCase):
    def test_isolation(self):
        arr = torch.arange(48.0).reshape(2, 2, 4, 3)
        u = p.directions(arr)
        np.testing.assert_array_equal(u, p.directions(arr[:, :, [1, 0, 2, 3]]))
        arr[:, :, 3] = 0
        np.testing.assert_array_equal(u[:, :, 0], p.directions(arr)[:, :, 0])

    def test_write(self):
        h = torch.ones(2, 4, 9)
        d = torch.eye(2, 9)
        y = p.write(h, d)
        torch.testing.assert_close((y - h)[:, -1].norm(dim=1), torch.full((2,), 0.3))
        torch.testing.assert_close(p.write(h, -d) + y, 2 * h)
        torch.testing.assert_close(p.write(h, d * 0), h)
        torch.testing.assert_close(y[:, :-1], h[:, :-1])

    def test_hooks(self):
        net = Toy().eval()
        x = torch.tensor([[1, 2, 3]])
        bag, off = p.forward(net, net.block, x, encode=True)
        self.assertEqual(set(bag), {"mid", "final"})
        move = torch.ones((1, 4))
        altered, z = p.forward(net, net.block, x, move)
        self.assertFalse(torch.equal(z, off))
        torch.testing.assert_close(altered["ratio"], torch.tensor([0.1]))
        torch.testing.assert_close(off, p.raw_logits(net, x))
        with self.assertRaises(ValueError):
            p.forward(net, net.block, x, move[:, :2])
        self.assertFalse(net.block._forward_pre_hooks)

    def test_questions(self):
        lines = np.array([["alpha", "beta", "gamma", "omega"]] * 128).reshape(64, 2, 4)
        bank, questions = p.prompts(lines)
        self.assertEqual(len(bank), 512)
        self.assertEqual(len(questions), 512)
        self.assertIn("A: alpha", questions[0])
        self.assertIn("A: beta", questions[1])
        self.assertNotIn("omega", questions[0])
        self.assertIn("omega", questions[2])
