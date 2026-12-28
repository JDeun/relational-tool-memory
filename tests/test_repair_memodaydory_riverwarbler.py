import unittest

import numpy as np
import rtm_repair_memodaydory_riverwarbler as r
import torch


class Trust(unittest.TestCase):
    def test_no_double(self):
        old, now, _, _ = r.make(np.random.default_rng(436))
        _, parts = r.prepare(old, now)
        w = np.array([0.17, 0.13, 0.21, 0.49])
        m, z = r.h.mix(parts, w)
        post = r.o.normalize(np.column_stack([t[0].sum(1) for t in parts]) * w)
        a, b = r.combine(parts, post)
        np.testing.assert_allclose(r.o.normalize(a), r.o.normalize(m))
        np.testing.assert_allclose(16 * b, z / m.sum(1)[:, None, None, None])

    def test_all(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(956)
        data, scale = r.dataset(rng, 6)
        bundle, _ = r.setup(827, rng, data, 2)
        a = r.test(rng, bundle, scale, 16, 2, 1)
        for k in r.d.MODES:
            for j in (0, 1):
                self.assertLessEqual(a[k][j][0], a["oracle"][j][0] + 1e-9)
