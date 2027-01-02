import unittest

import rtm_repair_memodaydory_greenwing as t
import torch


class Context(unittest.TestCase):
    def test_cue(self):
        g = torch.Generator().manual_seed(41609999)
        x, y = t.stream(g, 9)
        self.assertTrue(
            torch.equal(y * 1.5, x[torch.arange(9), x[:, 7, :2].argmax(1), 2])
        )

    def test_independent(self):
        row = t.delta(
            torch.tensor([1.0, 1.0]),
            torch.tensor([-1.0, 1.0]),
            torch.tensor([1.0, -1.0]),
        )
        self.assertEqual((row["fix"], row["lost"]), (1, 0))
