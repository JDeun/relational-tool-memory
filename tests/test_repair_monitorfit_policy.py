import unittest

import numpy as np
import rtm_repair_monitorfit_policy as p


class Monitor(unittest.TestCase):
    def test_fit(self):
        mean, pe, post = p.fit()
        np.testing.assert_allclose(post.sum(-1), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mean[:, :, 3, 0], np.tile(p.peer.fit()[1], (17, 1)))
        self.assertTrue((mean[:, :, 5:7] == -1).all())
        self.assertGreater(
            abs(pe[..., 0] - mean[:, :, 0, 0] * mean[:, :, 0, 1]).max(), 0.0001
        )
        self.assertTrue((np.diff(mean[:, 4, 0, 1]) > 0).all())
        laws = p.counts(p.ENV[-2:])
        np.testing.assert_allclose(laws[0].sum(0), laws[1].sum(0), atol=1e-12)
        self.assertGreater(abs(laws[0].sum(1) - laws[1].sum(1)).max(), 0.1)

    def test_visibility(self):
        q = np.full((8, 4, 16), 0.5)
        matches = np.broadcast_to(p.H[None, :, :, None, None], (8, 4, 2, 2, 16)).copy()
        matches[:, :, :, 1] *= -1
        y = p.decide(q, matches, *p.fit()[:2])
        self.assertTrue((y[..., 1] == y[:, :1, ..., 1]).all())
        self.assertTrue((y[..., 2] == y[:, :, :1, ..., 2]).all())
        self.assertTrue(
            (y[..., 5] == np.arange(4)[None, None, None, :, None, None, None]).all()
        )
        self.assertTrue((y[..., 4] == y[..., 5]).all())
        self.assertTrue((y[:, :, :, 0, :, 0, :, 6] == 0).all())
        self.assertTrue((y[:, :, :, 0, :, 1, :, 6] != 0).all())
        with self.assertRaises(ValueError):
            p.decide(q, -matches * 0, *p.fit()[:2])
