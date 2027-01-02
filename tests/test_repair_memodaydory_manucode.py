import unittest

import rtm_repair_memodaydory_manucode as c
import torch


class Gain(unittest.TestCase):
    def test_small(self):
        z = torch.tensor([1.0, 0.25, 0.125], dtype=torch.double)
        first = torch.tensor([-0.25, 0.5, 0.75, 0.0], dtype=torch.double)
        b = torch.tensor([0.5, 0.5, 0.0, 0.75], dtype=torch.double)
        expect = (b[:, None] * z - first[:, None].abs()).relu().mean(1) / 2
        self.assertTrue(torch.allclose(c.utility(first, b, z), expect))
