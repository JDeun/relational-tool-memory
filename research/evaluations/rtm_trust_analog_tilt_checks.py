"""R1838–39. Check vertex extrema, joint recovery and vectorized gradients."""

import unittest

import numpy as np
import rtm_trust_analog_tilt as tilt
import rtm_trust_analog_write_checks as example
import torch


class CauseTilt(unittest.TestCase):
    def setUp(self):
        d = example.Analog()
        d.setUp()
        self.pair = d.pair
        self.rng = np.random.default_rng(183801)

    def test_vertex_bound(self):
        e = 0.1
        j, c = tilt.causes.joint(self.pair, e)
        corners, err = tilt.causes.verify(
            self.pair, e, tilt.causes.VERTICES[:, None, :]
        )
        self.assertEqual(corners.shape, (16, 2, 14))
        self.assertLess(err, 1e-12)
        w = self.rng.uniform(0.5, 2, (257, 14, 4))
        p, _ = tilt.causes.verify(self.pair, e, w)
        self.assertTrue((p >= corners.min(0) - 1e-12).all())
        self.assertTrue((p <= corners.max(0) + 1e-12).all())
        np.testing.assert_allclose(corners[0], j[..., 1].sum(-1), atol=1e-12)
        self.assertEqual(c.shape, (2, 14))

    def test_vectorized(self):
        s = torch.tensor(self.rng.normal(size=(8, 14, 4)), requires_grad=True)
        j = tilt.context(self.pair)
        w = tilt.factors(s).detach().numpy()
        for i, e in enumerate(tilt.mem.proj.RATES):
            p, err = tilt.causes.verify(self.pair, e, w)
            a = tilt.predict(j[i], s)
            np.testing.assert_allclose(p, a.detach().numpy(), atol=1e-12, rtol=0)
            self.assertLess(err, 1e-12)
        train = tilt.predict(j, s[0])
        self.assertEqual(train.shape, (3, 2, 14))
        train.sum().backward()
        self.assertTrue(s.grad.isfinite().all())
        self.assertGreater(s.grad.abs().max().item(), 0.0)

    def test_marginal(self):
        j = tilt.context(self.pair)
        p = tilt.predict(j, torch.zeros((14, 4), dtype=torch.float64))
        torch.testing.assert_close(p, j[..., 1].sum(-1), atol=1e-12, rtol=0)
        flipped = (self.pair[0][[1, 0, 2]], self.pair[1][::-1])
        s = torch.from_numpy(self.rng.normal(size=(14, 4)))
        torch.testing.assert_close(
            tilt.predict(tilt.context(flipped), s),
            tilt.predict(j, s).flip(1),
            atol=1e-12,
            rtol=0,
        )
