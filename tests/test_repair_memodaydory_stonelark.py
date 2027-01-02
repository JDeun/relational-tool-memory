import unittest

import numpy as np
import rtm_repair_memodaydory_stonelark as q
import torch


class Joint(unittest.TestCase):
    def test_subspace(self):
        rng = np.random.default_rng(82999001)
        p = q.j.init(rng)
        pack = [q.j.vec(rng.normal(size=(16, d))) for d in (8, 4, 4)]
        h = q.j.vec(rng.normal(size=8))
        m = q.projection(h)
        torch.testing.assert_close(m @ m, m)
        self.assertEqual(int(torch.linalg.matrix_rank(torch.eye(8) - m)), 7)
        for k in ("project", "replace"):
            torch.testing.assert_close(
                q.write(m, pack, p, k) @ h, pack[0] @ h, atol=1.0e-11, rtol=0
            )
