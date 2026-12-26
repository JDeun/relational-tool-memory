"""R1850. Compare one-reply reconstruction with the paired scoring procedure."""

import unittest

import numpy as np
import rtm_trust_analog_likelihood_score as score
import rtm_trust_analog_write_checks as fixture
import torch


class Score(unittest.TestCase):
    def test_individual(self):
        d = fixture.Analog()
        d.setUp()
        z, q = d.pair
        ctx = score.fit.context(d.pair)
        values = np.random.default_rng(185001).normal(size=(2, 8, 14, 4))
        for e in (0.01, 0.1, 0.25):
            prob = score.predicted(ctx, values, e)
            self.assertEqual(prob.shape, (2, 8, 2, 14, 4, 2))
            for i in range(2):
                _, side, j = score.fit.from_reply(z[i], z[2], q[i])
                orientation = np.broadcast_to(
                    np.array([1.0, -1.0])[:, None, None, None] * side[:, None, None],
                    j.shape,
                )
                local = torch.from_numpy(np.stack([j, orientation]))
                part = score.predicted(local, values, e)
                np.testing.assert_allclose(
                    part[:, :, 0], prob[:, :, i], atol=1e-12, rtol=0
                )
        stages = np.arange(14).reshape(2, 7) % 5
        base = score.fit.tilt.causes.joint(d.pair, 0.1)[0]
        zero = np.zeros_like(values[0])
        got = score.events(base, score.predicted(ctx, zero, 0.1), stages)
        ref = score.prev.contrast.events(base, zero, stages)
        for a, b in zip(got, ref, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
