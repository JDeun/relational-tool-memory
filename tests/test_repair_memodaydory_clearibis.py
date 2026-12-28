import unittest

import numpy as np
import rtm_repair_memodaydory_clearibis as a
import torch


class Continuation(unittest.TestCase):
    def test_suffix(self):
        rng = np.random.default_rng(122199001)
        _, _, base, _ = a.b.i.j.r.init(122199002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        x = a.b.vec(rng.normal(size=(16, 16, 8)))
        s = a.representation(base, head, x[:, :8])[-1]
        y = base.layer(base.layer(base.layer(x, 0), 1), 2)
        torch.testing.assert_close(
            a.resume(base, x[:, :8], x[:, 8:], s), y[:, 8:], rtol=0.0, atol=1.0e-11
        )
