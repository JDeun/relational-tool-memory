import unittest

import rtm_repair_memodaydory_frostlinnet as t


class Dependence(unittest.TestCase):
    def test_marginal(self):
        v = t.v
        p = v.vec([[[0.25], [0.5], [0.25]]])
        ix = v.torch.tensor([[0, 1]])
        y = v.torch.tensor([[False, False]])
        self.assertGreater(
            float(v.loss(p, ix, y, True)), 2 * float(v.loss(p, ix, y, False))
        )
