import unittest

import numpy as np
import rtm_repair_memodaydory_palecrow as f


class Normalize(unittest.TestCase):
    def test_density(self):
        net = f.train(np.random.default_rng(81799001))
        self.assertAlmostEqual(net.prior.sum(), 1.0)
        for mode in ("all", "independent"):
            total = sum(
                f.likelihood(net, f.ACT, f.ACT * 0 + y, 0.78, mode) for y in f.c.Y
            )
            np.testing.assert_allclose(total, 1.0)

    def test_withdraw(self):
        rng = np.random.default_rng(81799002)
        net = f.train(rng)
        d = f.c.draw(rng, 16, 3)
        s = f.posterior(net, d.history)
        i, j = f.random_ids(rng, 16)
        np.testing.assert_allclose(
            f.read(net, s, (i, i * 0 + 2, j, j * 0 + 2, 0.56)), s
        )
