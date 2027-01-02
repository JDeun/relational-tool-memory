"""R7857. Compare four intersection tests against a direct probability oracle."""

import unittest

import numpy as np
import rtm_repair_memopickguard_verify as v
import test_repair_memopickrisk_verify as prior


def _oracle(d, z, baseline, reference):
    old = 1 - np.minimum(0.5, (np.arange(13) + 1) / 14)
    i, j = np.indices((9, 5))
    mixed = prior._mix()
    estimates = (mixed, (j + 1) / 6, (i + j + 1) / 14, mixed)
    left, right = baseline["strength"].reshape(-1, 2).T
    estimates = np.stack(estimates, axis=-1)[:, :, None, :]
    past = old[:, None]
    reliable = past > estimates + np.array([0.0, 0.0, 0.0, 0.1]) + 1e-12
    weighted = (2 * past - 1) * left[:, None, None, None, None] > (
        2 * estimates - 1
    ) * right[:, None, None, None, None] + 1e-12
    select = (reliable & weighted).reshape(len(left), 585, 4)
    rates = np.zeros_like(baseline["older"])
    scores = np.zeros((2, 2, 64, 2, 5, 9))
    a, b = np.moveaxis(d["support"][..., 0, :2, :, :].sum(-2), -1, 0)
    direct = np.sign(a - b)
    for regime, k, qidx in np.ndindex(2, 2, 5):
        q = (11 + 2 * qidx) / 20
        drift = k / 4
        law = (
            prior._law(8, 1.5 - q if regime else q)[:, None, None]
            * prior._law(4, q)[None, :, None]
            * prior._law(12, drift)
        )
        mass = rates[regime, :, :, :, :, k, qidx]
        mass[:] = np.einsum("riw,i->rw", select, law.ravel()).reshape(64, 2, 2, 2, 4)
        for probe, truth, old_err, new_err in np.ndindex(2, 2, 2, 2):
            h, n = truth ^ old_err, truth ^ new_err
            weight = (
                0.25 * (drift if old_err else 1 - drift) * (1 - q if new_err else q)
            )

            def accuracy(vote, truth=truth):
                return (vote == 1 - 2 * truth) + 0.5 * (vote == 0)

            learned, old_path, new_path = [
                accuracy(z["vote"][:, :, probe, h, n, channel]) for channel in (0, 5, 6)
            ]
            old_sign, new_sign = accuracy(direct[:, probe, h, n]).T
            t = mass[:, probe, h, n]
            out = scores[regime, :, :, k, qidx]
            out[..., :4] += weight * (
                t * old_path[..., None] + (1 - t) * learned[..., None]
            )
            out[..., 7] += weight * (t[:, 0] * old_path + (1 - t[:, 0]) * new_path)
            out[..., 8] += weight * (t[:, 0] * old_sign + (1 - t[:, 0]) * new_sign)
    groups = scores.reshape(2, 2, 16, 4, 2, 5, 9).mean(3)
    groups[..., 4:7] = reference["groups"][..., [0, 1, 4]]
    return {"older": rates}, {"groups": groups, "summary": groups.mean((2, 3, 4))}


class TestGuardedFallback(unittest.TestCase):
    def test_all_paths(self):
        d, z = prior._inputs()
        base, prior_metrics = prior._oracle(d, z)
        x, y = _oracle(d, z, base, prior_metrics)
        metrics = v.verify(d, z, base, x, y)
        np.testing.assert_allclose(metrics["groups"], y["groups"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            metrics["summary"][:, 0, 8], metrics["summary"][:, 1, 8]
        )

    def test_strict_boundaries(self):
        # The reliability inputs are twice each probability minus one.
        self.assertFalse(v._choose(0.5, 0.5, 1, 0, 0))
        self.assertFalse(v._choose(0.5, 0.25, 0.5, 1, 0))
        self.assertFalse(v._choose(0.5, 0.3, 1, 1, 0.1))
        self.assertFalse(v._choose(0.5, 0.3 - 1.5e-12, 1, 1, 0.1))
        self.assertTrue(v._choose(0.5, 0.3 - 3e-12, 1, 1, 0.1))
        self.assertTrue(v._choose(0.5, 0.25, 0.5 + 3e-12, 1, 0))
        self.assertFalse(v._choose(0.5, 0.25, 0.5 + 1e-12, 1, 0))
        self.assertTrue(v._choose(0.5, -0.4, 0, 1, 0))

    def test_nesting_and_ties(self):
        d, _ = prior._inputs()
        strength, _ = v.risk._evidence(d)
        before = v.risk._override(strength)
        after = v._override(strength)
        self.assertTrue((after[..., 0] <= before[..., :2].min(-1) + 1e-12).all())
        self.assertTrue((after[..., 3] <= after[..., 0] + 1e-12).all())
        np.testing.assert_array_equal(after[:, 0], 0)
        self.assertGreater(
            abs(after[..., 0] - before[..., 0] * before[..., 1]).max(), 0.001
        )

    def test_corruption(self):
        d, z = prior._inputs()
        base, ref = prior._oracle(d, z)
        x, y = _oracle(d, z, base, ref)
        with self.assertRaises(AssertionError):
            v.verify(d, z, base, x, dict(y, summary=y["summary"] + 0.001))
        with self.assertRaises(AssertionError):
            v.verify(d, z, base, {"older": x["older"] * 0.99}, y)
        base["older"][0, 0, 0, 0, 0, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            v.verify(d, z, base, x, y)
