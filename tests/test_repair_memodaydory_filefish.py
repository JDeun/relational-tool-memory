import unittest

import rtm_repair_memodaydory_filefish as f
import torch


class Test(unittest.TestCase):
    def test_ties(self):
        state = f.s.State(
            torch.tensor([[-0.1, 0.2, 0.0]]), torch.tensor([[0.6, 0.6, 0.3]])
        )
        c = torch.zeros(1, 3, 2, dtype=torch.long)
        c[0, 0, 1] = 1
        self.assertEqual(
            [f.choose(state, c, p).item() for p in f.POLICIES], [1, 2, 0, 2]
        )

    def test_uniform(self):
        c = torch.tensor([[[0, i] for i in [4, 3, 4, 1, 2, 1, 1, 3]]])
        s = f.s.narrow(c, torch.ones(8, dtype=f.s.D) / 8, "free")
        self.assertEqual(
            f.choose(s, c, "gain_info").item(), f.choose(s, c, "info").item()
        )
