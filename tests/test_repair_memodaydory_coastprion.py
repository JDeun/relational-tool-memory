import unittest

import numpy as np
import rtm_repair_memodaydory_coastprion as t


class Hidden(unittest.TestCase):
    def test_mass(self):
        r = np.random.default_rng(88443)
        m = t.fit(r, 32)
        o, z = t.g.panel(r, 3, 12)
        for k in t.DEPTH:
            for v in t.infer(m, o.events[:, :k]).values():
                np.testing.assert_allclose(v.sum((2, 3)), 1)
                a, _y, p = t.act(o, z, v)
                np.testing.assert_allclose(p.sum(1), 1)
                np.testing.assert_array_equal(
                    t.quality(v).round(12).max(1),
                    t.quality(v).round(12)[np.arange(12), a],
                )

    def test_labels(self):
        rng = np.random.default_rng(88444)
        o, z = t.pool(rng, 30)
        np.testing.assert_array_equal(t.resolved(o, z), np.array([0, 2, 3])[z.cause])
