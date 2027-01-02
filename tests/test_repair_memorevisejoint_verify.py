"""Synthetic checks for R7875 with analytic expectations of signed gains."""

import unittest

import numpy as np
import rtm_repair_memorevisejoint_verify as verifier


def _scores(v):
    groups = np.empty((2, 16, 4, 17))
    flips = np.empty((2, 16, 4, 5, 2))
    for i, (a, b) in enumerate(((0, 0), (0.25, 0.1), (0.1, 0.25), (0.25, 0.25))):
        joint = np.outer([1 - a, a], [1 - b, b])
        sign = (joint - joint[::-1, ::-1]) / 2
        mass = (joint + joint[::-1, ::-1]) / 2
        hits = 0.5 + 0.5 * (v * sign[:, :, None]).sum((3, 4))
        groups[:, :, i] = hits.reshape(2, 16, 8, 17).mean(2)
        # E[|change|] is independent of truth. Its sum and difference
        # with the signed gain recover help and harm separately.
        for k, (u, w) in enumerate(((0, 10), (0, 11), (0, 15), (10, 16), (0, 4))):
            size = 0.5 * (abs(v[..., u] - v[..., w]) * mass).sum((3, 4))
            gain = hits[..., u] - hits[..., w]
            both = np.stack((size + gain, size - gain), -1) / 2
            flips[:, :, i, k] = both.reshape(2, 16, 8, 2).mean(2)
    return {"groups": groups, "summary": groups.mean((1, 2)), "flips": flips}


def _example():
    rng = np.random.default_rng(7875)
    logits = rng.integers(-5, 6, (2, 64, 2, 2, 2, 2, 12, 2)).astype(float)
    logits[0, ..., [0, 4, 10], :] = 0
    logits[0, ..., 0, 0, 0] = 2 - 4 * np.arange(2)[:, None]
    logits[0, ..., 0, 10, 0] = 2 - 4 * np.arange(2)
    gaps = logits[..., 0] - logits[..., 1]
    neural = (gaps[..., 0, :] - gaps[..., 1, :]) / 2
    controls = rng.normal(size=(*neural.shape[:-1], 3))
    m = np.concatenate((neural, controls), -1)
    extra = np.stack(
        (m[..., 10] + m[..., 11] - m[..., 7], m[..., 8] + m[..., 9] - m[..., 7]), -1
    )
    combined = np.concatenate((m, extra), -1)
    vote = np.sign(combined).astype(np.int8)
    vote[abs(combined) <= 1e-12] = 0
    z = {"margins": m, "vote": vote[..., :15]}
    x = {"vote": vote, "residual": m[..., [0, 10]] - extra, "extra": extra}
    return [{"logits": r} for r in logits], z, x, _scores(vote)


class TestReviseJoint(unittest.TestCase):
    def test_paired_changes(self):
        y = verifier.verify(*_example())
        np.testing.assert_allclose(y["flips"][0, 0, 1, 0], [0.075, 0.225])
        np.testing.assert_allclose(y["flips"][0, 0, 1, 4], [0.375, 0.125])
        np.testing.assert_allclose(y["groups"][0, 1, 2, [0, 4, 10]], [0.9, 0.5, 0.75])
        np.testing.assert_allclose(y["flips"][0, 1, 0, 0], [0.0, 0.0])

    def test_add_then_threshold(self):
        raw, z, _, _ = _example()
        for r in raw:
            r["logits"][:] = 0.0
            r["logits"][..., 0, 10, 0] = 1.2e-12
            r["logits"][..., 0, 11, 0] = 1.2e-12
            r["logits"][..., 0, 8, 0] = -2e-12
        z["margins"][..., :12] = 0
        z["margins"][..., 10:12] = 0.6e-12
        z["margins"][..., 8] = -1e-12
        z["vote"][..., :12] = 0
        policy = verifier._policy(raw, z)
        np.testing.assert_array_equal(policy["vote"][..., 15], 1)
        np.testing.assert_array_equal(policy["vote"][..., 16], 0)

    def test_corruption(self):
        raw, z, x, y = _example()
        raw[0]["logits"][0, 1, 1, 1, 0, 7, 0] += 1
        with self.assertRaisesRegex(AssertionError, "margins"):
            verifier.verify(raw, z, x, y)
        raw, z, x, y = _example()
        x["residual"][1, 1, 1, 1, 0, 1] += 0.25
        with self.assertRaisesRegex(AssertionError, "residual"):
            verifier.verify(raw, z, x, y)
        raw, z, x, y = _example()
        y["flips"][1, 0, 3, 3, 0] += 0.125
        with self.assertRaisesRegex(AssertionError, "flips"):
            verifier.verify(raw, z, x, y)
