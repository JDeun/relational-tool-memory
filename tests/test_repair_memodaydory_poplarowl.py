import unittest

import numpy as np
import rtm_repair_memodaydory_poplarowl as p


class Bridge(unittest.TestCase):
    def test_echo(self):
        rng = np.random.default_rng(89399001)
        x, y = p.inputs(rng, p.f.S)
        np.testing.assert_array_equal(x[:, -1, :4].sign().numpy(), p.f.S)
        np.testing.assert_array_equal(y[:, :4].numpy(), p.f.S)

    def test_zero(self):
        rng = np.random.default_rng(89399002)
        t = p.d.norm(rng.random((12, 96)))
        target = rng.random((96, 12))
        np.testing.assert_allclose(
            p.s.product(t, target, np.zeros((12, 4))), t @ target
        )
