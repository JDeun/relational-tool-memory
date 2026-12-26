"""General profile intervention vs known same-profile updates and causal gate derivatives."""

import unittest

import numpy as np
import rtm_cause_gate as gate
import rtm_profile_trial as t
import torch


class Checks(unittest.TestCase):
    def test_cause_gradient(self):
        rng = np.random.default_rng(77901)
        x = rng.random((128, 3, 2))
        x /= x.sum((1, 2), keepdims=True)
        p, g = gate.gradient(x)
        np.testing.assert_allclose(p, gate.correct(x, np.zeros_like(g)), atol=1e-12, rtol=0)
        for k in range(2):
            z = np.zeros_like(g)
            z[:, k] = 1e-5
            difference = (gate.correct(x, z) - gate.correct(x, -z)) / 2e-5
            np.testing.assert_allclose(difference, g[:, k], atol=1e-10, rtol=0)

    def test_other_profiles_normalize_and_same_reproduces(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(78001)

        def random(*dims):
            a = torch.rand(*dims, dtype=torch.float64, generator=rng)
            return a / a.sum(-1, keepdim=True)

        prior, first = random(2, 7)
        for point in (1, 2, 3):
            m = t.noise.causes.Filter(first, prior)
            alt = t.noise.causes.Filter(first, prior)
            ref = t.ret.rel.learn.FIXED(first, prior)
            for i in range(64):
                bit = 1 + i % 3
                indicator = ((torch.arange(16) >> bit) & 1) == i % 2
                obs = random(7, 16) * indicator
                base = random(7, 16)
                mass = m.observe(obs, base)
                reply = (i // 2) % 2
                result = t.finish(m, obs, point, reply)
                likelihood = 0.01 + 0.98 * (((torch.arange(16) >> point) & 1) == reply).double()
                direct = mass * likelihood
                torch.testing.assert_close(result, direct / direct.sum(), rtol=0, atol=1e-11)
                self.assertAlmostEqual(float(m.fixed.sum() + m.waiting.sum() + m.active.sum()), 1, places=11)
                if point == 1:
                    alt.observe(obs, base)
                    ref.observe(obs, base)
                    torch.testing.assert_close(
                        t.finish(alt, obs, bit, reply), ref.finish(bit, i % 2, reply)[0], rtol=0, atol=1e-11
                    )
                    torch.testing.assert_close(alt.active, ref.active, rtol=0, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
