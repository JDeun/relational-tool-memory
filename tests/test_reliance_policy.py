import unittest

import numpy as np
import rtm_exemplar_plan as old
import rtm_reliance_enumerate as audit
import rtm_reliance_policy as p
import rtm_reliance_risk as risk


def fake(seed=5941):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(64, 6))
    raw = rng.normal(size=(7, 64, 4, 2, 6))
    raw[4] = 0
    y = p.fit.HYP[rng.integers(0, 6, size=24)].astype(bool)
    return base, raw, y


class TestScoring(unittest.TestCase):
    def test_posterior_and_neutral(self):
        first = np.array([0.0, 1.0, 0.9, 0.7])
        weight, mass = p.posterior(first, 0.8)
        np.testing.assert_allclose((weight * mass).sum(-1), first)
        self.assertLess(weight[2, 0], weight[2, 1])
        w, _ = p.posterior(first, 0.5)
        np.testing.assert_array_equal(w[:, 0], first)
        np.testing.assert_array_equal(w[:, 1], first)
        with self.assertRaises(ValueError):
            p.posterior(first, 1.02)

    def test_conditional_factors(self):
        z, d, _ = fake()
        a, b, c = p.split(z, d[4])
        for q in (0.0, 0.05, 0.25, 0.41, 0.5, 0.72, 0.8, 1.0):
            w, m = p.posterior(b, q)
            combined = p.mix(c, w)
            expected = p.fit.forecasts(
                np.broadcast_to(z[:, None, None], (64, 4, 2, 6)), q
            )
            np.testing.assert_allclose(combined, expected, atol=1e-13, rtol=0)
            np.testing.assert_allclose(
                (combined * m[..., None]).sum(-2), a, atol=1e-13, rtol=0
            )

    def test_fits_independent_of_new(self):
        z, d, y = fake()
        a = p.calibrate(z, -z, d, y)
        d[:, 40:] *= -3
        z[40:] *= -1.25
        b = p.calibrate(z, -z, d, y)
        for k in ("scale", "beta", "validation", "betaLoss"):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse(np.array_equal(a["prior"], b["prior"]))
        with self.assertRaises(ValueError):
            p.calibrate(z, z, d, y[:16])

    def test_match_archive(self):
        v = old.io.load(old.DEST, old.PINS[5934])
        for i in range(2):
            z = np.concatenate([v["features"][i, :, 0, 0, :, :5], np.zeros((24, 6, 5))])
            for j in (4, 7):
                p.prior_score(z, v, i, j)

    def test_scores_and_tampering(self):
        z, d, y = fake()
        fit = p.calibrate(z, -z, d, y)
        v = {**fit, **p.freeze(fit)}
        np.testing.assert_array_equal(
            v["mask"][:9], np.broadcast_to(v["mask"][0], v["mask"][:9].shape)
        )
        v = {k: np.stack([a, a]) for k, a in v.items()}
        v.update(p.trust.policies())
        r = risk.compute(v, {"truth": y, "reply": y})
        self.assertLess(audit.check(v, y, r["mass"], r["tool"]), 1e-12)
        self.assertEqual(r["qualified"].shape, (2, 2, 2))
        v["mask"][0, 0, 6, 0, 0, 0] = True
        with self.assertRaises(ValueError):
            risk.compute(v, {"truth": y, "reply": y})

    def test_external_projection_agrees_on_linear_network(self):
        rng = np.random.default_rng(1)
        step = rng.normal(size=(64, 4, 2, 3, 2))
        g = rng.normal(size=(64, 4, 2))
        logits = np.zeros((64, 4, 2, 3, 2, 5, 2))
        logits[..., 0, 0] = step * g[:, p.fit.OTHER][:, :, None]
        m, d = p.shifts(
            {"logits": logits, "step": step, "projected": g, "sensitivity": 0.45}
        )
        np.testing.assert_allclose(d[0], d[6])
        np.testing.assert_array_equal(m[4], 0)
