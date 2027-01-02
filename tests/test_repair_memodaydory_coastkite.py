import unittest

import numpy as np
import rtm_repair_memodaydory_coastkite as t
import torch


class Shape(unittest.TestCase):
    def test_units(self):
        class Id:
            def layer(self, x, i):
                return x

        pack = t.inputs(Id())
        self.assertEqual([tuple(p.shape) for p in pack[1:]], [(8, 3, 14), (8, 7)])
        params = [t.v.vec(np.zeros(s)) for s in ((14, 8), (7, 8), (8, 8), (8,))]
        for k in t.MODES:
            self.assertTrue(
                torch.equal(t.logits(Id(), pack, params, k), t.v.vec(np.zeros((8, 8))))
            )
