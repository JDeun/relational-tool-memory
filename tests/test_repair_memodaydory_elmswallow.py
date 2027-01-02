import unittest

import numpy as np
import rtm_repair_memodaydory_elmswallow as x


class Online(unittest.TestCase):
    def test_history(self):
        rng = np.random.default_rng(91399001)
        m, rho = x.t.train(rng)
        v, g, r = x.t.past(rng, x.f.links(rng), 1, 2)
        k = x.f.kernel(rho)
        w, z, _, _ = x.run(m, k, v, g, r, "random")
        np.testing.assert_array_equal(z.j, r.j)
        np.testing.assert_array_equal(z.z, x.t.execute(v, r, r.j).z)
        np.testing.assert_allclose(w, x.s.trust(m, k, z, g))
