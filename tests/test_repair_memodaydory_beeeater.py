import unittest

import rtm_repair_memodaydory_beeeater as b
import torch


class Uncertain(unittest.TestCase):
    def test_hard_update(self):
        z = torch.arange(12, dtype=b.D).view(2, 3, 2)
        u = torch.tensor([1.0, 0.0], dtype=b.D)
        self.assertEqual(b.update(z, u, u).tolist(), [[2.0, 5.0], [10.0, 9.0]])

    def test_joint(self):
        z = torch.arange(18, dtype=b.D).view(3, 3, 2)
        p = torch.tensor([0.125, 0.75, 0.25], dtype=b.D)
        torch.testing.assert_close(
            b.exact(z, p, 1 - p, p), b.y.mix(b.update(z, p, 1 - p), p)
        )
