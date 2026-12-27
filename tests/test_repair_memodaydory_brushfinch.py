import unittest

import rtm_repair_memodaydory_brushfinch as b
import torch


class Reading(unittest.TestCase):
    def test_flip(self):
        z = torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]], dtype=b.l.D)
        self.assertEqual(b.estimate([z], [1], -1, [1.0, 1.0]).tolist(), [0.5, 0.5, 0])
        self.assertEqual(b.estimate([z], [1], 1, [1.0, 1.0]).tolist(), [0, 0, 1])

    def test_weights(self):
        z = torch.tensor([[1.0, 1.0, 1.0]], dtype=b.l.D)
        self.assertEqual(
            b.estimate([z, -z], [0.25, 0.75], 1, [1.0, 1.0]).tolist(), [0.25, 0.75, 0]
        )
