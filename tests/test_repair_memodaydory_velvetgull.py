import unittest

import numpy as np
import rtm_repair_memodaydory_velvetgull as t
import torch


class Risk(unittest.TestCase):
    def test_joint(self):
        p = t.vec([[[0.5], [0.2], [0.3]]] * 3)
        ix = torch.tensor([[0, 1]] * 3)
        y = torch.tensor([[0, 0], [1, 0], [0, 1]]).bool()
        self.assertAlmostEqual(
            float(t.loss(p, ix, y, True)),
            float(-np.log([0.5, 0.2, 0.3]).mean()),
            places=6,
        )

    def test_shapes(self):
        rng = np.random.default_rng(86108)
        a, _ = t.g.generate(rng, t.g.ENV[0])
        self.assertEqual(
            [v.shape for v in t.features(a)], [(9, 8), (8, 8), (9,), (9, 4)]
        )
