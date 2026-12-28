import unittest

import numpy as np
import rtm_repair_memodaydory_pepperhawk as p


class Bias(unittest.TestCase):
    def test_hidden(self):
        rng = np.random.default_rng(85399001)
        ep = p.draw(rng, 20)
        a = p.log(ep)
        v = ep.dev._replace(kind=(ep.dev.kind + 1) % 3, sign=-ep.dev.sign)
        b = p.log(ep._replace(dev=v))
        np.testing.assert_array_equal([a.i, a.j], [b.i, b.j])

    def test_maps(self):
        rates = p.h.maps(p.train(np.random.default_rng(85399002)))
        np.testing.assert_allclose(rates[0], rates[1, :, :, ::-1])
        self.assertAlmostEqual(float(rates[2].std()), 0)
