import unittest

import numpy as np
import rtm_repair_memodaydory_smaltkite as d


class Order(unittest.TestCase):
    def test_chain(self):
        net = d.model(np.ones(16) / 16, [0.6, 0.5])
        rng = np.random.default_rng(79599001)
        x = d.c.prefix(d.c.draw(rng, 20, 5))
        prior = net.prior[None]
        for i in range(7):
            prior = d.norm(
                prior * (1 + np.einsum("njs,kjs->nkj", x[:, i], net.emit[:, i])).prod(2)
            )
        np.testing.assert_allclose(prior, d.posterior(x, net), atol=1.0e-12)

    def test_zero(self):
        net = d.model(np.ones(16) / 16, [0.6, 0.5])
        x = np.zeros((2, 7, 4, 3))
        np.testing.assert_allclose(d.posterior(x, net) @ d.TYPE, 0.1, atol=1.0e-12)

    def test_polarity(self):
        j = d.MODE == 9
        self.assertTrue(
            np.array_equal(
                d.law(8)[0][
                    j,
                    :,
                    :,
                ],
                d.law(8)[0][d.MODE == 0] * np.array([1, -1, -1]),
            )
        )
