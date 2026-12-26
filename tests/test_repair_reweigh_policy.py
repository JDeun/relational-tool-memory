import unittest

import numpy as np
import rtm_repair_reweigh_policy as p
import rtm_repair_reweigh_review as ref


class Routing(unittest.TestCase):
    def test_relabel(self):
        rng = np.random.default_rng(7273)
        x = rng.dirichlet([1] * 4, size=p.prev.PATH)
        code = rng.integers(4, size=p.prev.PATH)
        a = p.route(x, code)
        for u, v in zip(a, ref.route(x, code), strict=True):
            np.testing.assert_allclose(u, v, atol=1e-12)
        for mask in p.H:
            perm = ((p.H * mask)[:, None] == p.H).all(-1).argmax(-1)
            b = p.route(x[..., perm], perm[code])
            np.testing.assert_allclose(a[0], b[0], atol=1e-12)
            np.testing.assert_array_equal(a[1], b[1])

    def test_all_actions(self):
        code = np.zeros(p.prev.PATH, dtype=int)
        for sample, mode in [
            ([0.25] * 4, 0),
            ([1, 0, 0, 0], 1),
            ([0.5, 0, 0, 0.5], 2),
            ([0.5, 0, 0.5, 0], 3),
        ]:
            _, u, _ = p.route(
                np.broadcast_to(np.array(sample), (*p.prev.PATH, 4)), code
            )
            self.assertTrue((u == mode).all())
        with self.assertRaises(ValueError):
            p.route(np.ones((*p.prev.PATH, 4)), code)
