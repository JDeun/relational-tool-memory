import unittest

import numpy as np
import rtm_repair_memodaydory_snowychat as s
import torch


class Joint(unittest.TestCase):
    def test_rank(self):
        rng = np.random.default_rng(86999001)
        head = s.vec(rng.normal(size=(8, 6)))
        proj = s.projections(head)
        pack = [s.vec(rng.normal(size=(10, d))) for d in (8, 4, 4)]
        w = [s.vec(rng.normal(size=(4, 8))) for _ in range(2)]
        for key, r in zip(s.NAMES, (2, 4, 6), strict=True):
            self.assertEqual(int(torch.linalg.matrix_rank(proj[key])), r)
            result = s.state(proj, pack, w, key)
            torch.testing.assert_close(
                result @ head[:, :r], pack[0] @ head[:, :r], rtol=0, atol=1.0e-10
            )
