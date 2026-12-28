import unittest

import numpy as np
import rtm_repair_memodaydory_hollyswift as h


class Raw(unittest.TestCase):
    def test_reorder(self):
        rng = np.random.default_rng(88446)
        p = h.fit_link(rng, 48)
        o, _z = h.g.panel(rng, 3, 12)
        u = h.links(o, p)
        v = h.links(o._replace(targets=o.targets[:, ::-1]), p)
        for k in u:
            np.testing.assert_allclose(u[k].sum(2), 1)
            np.testing.assert_allclose(u[k][:, :, [0, 2, 1, 3]], v[k])

    def test_mixture(self):
        y = np.eye(4)[None]
        p = np.array([[0.4, 0.3, 0.2, 0.1]])
        np.testing.assert_allclose(h.blend(y, p), p)
