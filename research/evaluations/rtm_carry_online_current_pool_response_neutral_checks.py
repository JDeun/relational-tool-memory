"""Independent regression, causal mask, fold and fixed-policy checks."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_neutral as study


class Neutral(unittest.TestCase):
    def test_fit(self):
        rng = np.random.default_rng(3000)
        x = rng.normal(size=(2, 2, 9, 4, 20))
        z = rng.normal(size=(2, 2, 9, 6, 4))
        z[..., 5, :] = 0
        d, y = rng.normal(size=(2, 2, 2, 9, 4))
        early = np.zeros_like(d, dtype=bool)
        early[..., 1:3] = True
        stats = study.moments(x, z, early, d, y)
        doc = study.fit([stats, None, stats, stats, stats], 1)
        self.assertNotIn(study.prev.TRIALS[1], doc["trained"])
        a = []
        b = []
        for h, s, p, t in np.ndindex(d.shape):
            if not early[h, s, p, t]:
                continue
            scale = np.sqrt(study.prev.old.W[p])
            a.append(
                scale
                * d[h, s, p, t]
                * np.outer(np.r_[1.0, z[h, s, p, 0]], x[h, s, p, t]).ravel()
            )
            b.append(-scale * y[h, s, p, t])
        rho = np.sum(np.square(a)) / 100
        ref = np.linalg.lstsq(
            np.vstack([a, np.eye(100) * np.sqrt(rho)]), np.pad(b, (0, 100)), rcond=None
        )[0]
        np.testing.assert_allclose(
            ref, np.ravel(doc["weights"]["internal"]["theta"]), rtol=0, atol=1e-12
        )
        u = study.decisions((x, z, early, d, y), doc["weights"])
        self.assertFalse(u[..., 0].any() or u[..., -1].any())
        z[..., 0, :] = 0
        v = study.decisions((x, z, early, None, None), doc["weights"])
        np.testing.assert_array_equal(v[:, :, :, 0], u[:, :, :, 5])

    def test_certificate(self):
        ref = {
            "rows": {
                k: {"means": {"internal": [-1.0, -5.0, -3.0, -3.0, -2.0, 0.0, 0.0]}}
                for k in (
                    "usual/fourth/all",
                    "shifted/alarm/all",
                    "shifted/fourth/fault",
                )
            }
        }
        cert = study.certificate(ref)
        self.assertTrue(cert["excluded"])
        self.assertEqual(cert["sum"], [-4.0, -4.0])


if __name__ == "__main__":
    unittest.main()
