import unittest

import rtm_repair_memodaydory_bateleur as b
import torch


class Trust(unittest.TestCase):
    def test_expression(self):
        z = torch.arange(64, dtype=b.D).reshape(4, 2, 8) / 64
        p = torch.eye(8, dtype=b.D)[:2]
        self.assertTrue(torch.allclose(b.score(z, p), b.score(z, p[:1].T @ p[1:])))
        self.assertTrue(
            torch.equal(b.score(z, p), -b.score(z * torch.tensor([[-1.0], [1.0]]), p))
        )

    def test_labels(self):
        z = torch.eye(8, dtype=b.D)[:2][None].repeat(2, 1, 1)
        z[1, 0] *= -1
        y = torch.tensor([1.0, -1.0], dtype=b.D)
        initial, p = b.train(z, y)
        self.assertTrue((y * b.score(z, p) > y * b.score(z, initial)).all())
