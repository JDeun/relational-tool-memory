import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_megrez as m
import torch


class TestMegrez(unittest.TestCase):
    def test_encoding(self):
        self.assertEqual(
            m.features(torch.tensor([28])).tolist(), [[1, -1, 1, 0, 0, 1, 0]]
        )

    def test_drop(self):
        x = m.features(torch.arange(5))
        self.assertTrue(torch.equal(m.alter(x, "drop"), x[0].expand(5, 7)))

    def test_flip(self):
        x = m.features(torch.arange(5))
        self.assertTrue(torch.equal(m.alter(x, "flip"), x[[0, 2, 1, 4, 3]]))

    def test_empty(self):
        _, _, v = m.supervision({"counts": [0] * 40, "hits": [[0] * 40] * 2})
        self.assertTrue(torch.allclose(v, torch.full_like(v, 0.5)))

    def test_isolated(self):
        x = m.features(torch.tensor([0, 1, 5]))
        base = torch.zeros((3, 4, 3, 2), dtype=m.u.DT)
        mem = SimpleNamespace(previous=SimpleNamespace(state=base))
        out = m.write(mem, x, torch.ones(53, dtype=m.u.DT))
        self.assertTrue(torch.equal(out[0, :3], out[1, :3]))
        self.assertTrue(torch.equal(out[0, :2], out[2, :2]))
        self.assertEqual(float(out[1, 3].sum()), 6)
        self.assertEqual(float(base.sum()), 0)
