import unittest

import torch
from rtm_repair_followon_layer import REFERENCE, ResidualBank


class Residual(unittest.TestCase):
    def test_contextual_only(self):
        self.assertEqual(len(REFERENCE), 21)
        z = torch.zeros(64, 3, 3)
        z[:, 1, 0] = 1
        z[0, 1, 1] = 4
        memory = ResidualBank(z)
        ids = torch.tensor([[0, 1, 2, 3]])
        marks = torch.tensor([[1, 1, 1, 0]])
        hidden = torch.tensor([[[0.0, 0.0, 1.0]] * 4])

        def run(stage, s):
            return memory(hidden, ids, marks, (stage, torch.tensor([s])))

        edited, d, _ = run(19, -0.5)
        torch.testing.assert_close(
            edited[0, :, 1], torch.tensor([0.05, -0.05, -0.05, 0.0])
        )
        self.assertLessEqual(d.max().item(), 0.050001)
        self.assertFalse(run(19, 1)[1].any())
        self.assertGreater(run(37, 0)[0][0, 1, 0].item(), 0.0)
        torch.testing.assert_close(run(38, 1)[0], run(19, 0)[0])
        self.assertFalse(run(38, 1)[1][0, 3])
        with self.assertRaises(ValueError):
            run(42, 0)
