import unittest

import numpy as np
import rtm_repair_memodaydory_quartzmartin as t
import torch


class Restored(unittest.TestCase):
    def test_independent(self):
        class Net:
            def layer(self, x, i):
                return x

        base = t.h.backbone(Net())
        m = torch.eye(8, dtype=base[1][0].dtype)
        system = (base, {"split": [m, m, m[:, :4], m[0, :4]]})
        h = np.zeros((8, 4), int)
        h[0, 0] = 1
        v = np.array([0, -1, -1, -1])
        change = t.trial(system, h, 2, v, 0, ("event", 0))
        self.assertEqual(change[:5], [0, 0, 0, 1, 1])
        self.assertEqual(v[0], 0)
        self.assertEqual(h[0, 0], 1)
