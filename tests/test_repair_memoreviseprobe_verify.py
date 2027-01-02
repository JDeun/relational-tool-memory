"""Synthetic controls for R7869 with direct refresh of either record."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memoreviseprobe_verify as verifier

RATES = ((0.25, 0.10), (0.10, 0.25), (0.45, 0.05), (0.05, 0.45), (0.2, 0.2))


def _compare(a, b):
    return np.where(np.abs(a - b) <= 1e-10, 0.5, (a > b).astype(float))


def _binom(p, k):
    return comb(12, k) * p**k * (1 - p) ** (12 - k)


def _policy(d, dev):
    train = d["trainKey"].reshape(64, 2, 2, 2, 2, 3, 19)
    design = []
    labels = []
    for i, j, h in np.ndindex(64, 2, 2):
        design.append(np.r_[1, abs(train[i, j, h, 0, 0, 0])])
        labels.append(dev["runs"][i, j, 1] != dev["runs"][i, j, 2])
    design = np.array(design)
    coef = np.linalg.solve(design.T @ design + np.eye(20), design.T @ labels)
    test = d["testKey"][..., 0, :2, :]
    ability = np.clip(coef[0] + (abs(test) * coef[1:]).sum(-1), 0, 1)
    old, new = ability[..., 0], ability[..., 1]
    prob = np.zeros((64, 2, 2, 2, 5, 7))
    for i, (a, b) in enumerate(RATES):
        for h, k in np.ndindex(13, 13):
            mass = _binom(a, h) * _binom(b, k)
            prob[..., i, 0] += mass * _compare((h + 1) * old, (k + 1) * new)
            prob[..., i, 1] += mass * ((h > k) + 0.5 * (h == k))
        prob[..., i, 2] = _compare(old, new)
        prob[..., i, 3] = 0.5
        prob[..., i, 4] = 1 - prob[..., i, 0]
        prob[..., i, 5] = _compare(a * old, b * new)
        prob[..., i, 6] = (a > b) + 0.5 * (a == b)
    return {"coef": coef, "ability": ability, "older": prob}


def _scores(d, z, x):
    v = z["vote"]
    informative = d["runs"][:, :2, 1] != d["runs"][:, :2, 2]
    changed = np.zeros((64, 5, 7))
    scores = np.zeros((2, 64, 5, 15, 8))
    for i, (a, b) in enumerate(RATES):
        for t, j, h, k in np.ndindex(2, 2, 2, 2):
            p = 0.25 * (a if t != h else 1 - a) * (b if t != k else 1 - b)
            left = x["older"][:, j, h, k, i]
            for chance, u, w in ((left, t, k), (1 - left, h, t)):
                value = (1 + (1 - 2 * t) * v[:, :, j, u, w]) / 2
                scores[:, :, i, :, :7] += (
                    p * chance[None, :, None, :] * value[..., None]
                )
                different = ((h != u) & informative[:, j]) | (
                    (k != w) & informative[:, 1 - j]
                )
                changed[:, i] += p * chance * different[:, None]
            scores[:, :, i, :, 7] += p * (1 + (1 - 2 * t) * v[:, :, j, h, k]) / 2
    groups = scores.reshape(2, 16, 4, 5, 15, 8).mean(2)
    return {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "changed": changed.reshape(16, 4, 5, 7).mean(1),
    }


def _example():
    rng = np.random.default_rng(7869)
    dev = {"runs": rng.integers(2, size=(64, 3, 3)).astype(str)}
    d = {
        "runs": rng.integers(2, size=(64, 3, 3)).astype(str),
        "trainKey": rng.normal(size=(1024, 3, 19)),
        "testKey": rng.normal(size=(64, 2, 2, 2, 2, 3, 19)),
    }
    d["testKey"][:8] *= 50
    d["runs"][:4, :, 2] = d["runs"][:4, :, 1]
    v = rng.integers(-1, 2, size=(2, 64, 2, 2, 2, 15), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)[:, None]
    v[..., 1] = 1 - 2 * np.arange(2)
    v[..., 2] = 0
    z = {"vote": v}
    x = _policy(d, dev)
    return dev, d, z, x, _scores(d, z, x)


class TestReviseProbe(unittest.TestCase):
    def test_policy_and_refresh(self):
        dev, d, z, x, y = _example()
        result = verifier.verify(dev, d, z, x, y)
        np.testing.assert_allclose(result["changed"][0], 0)
        np.testing.assert_allclose(result["summary"][0, 2], 0.5)
        np.testing.assert_allclose(result["groups"][0, 3, 0, :2, 6], [1, 0.90])
        np.testing.assert_allclose(result["groups"][0, 3, 0, :2, 7], [0.75, 0.90])
        np.testing.assert_allclose(result["groups"][1, 5, 0, :2, 3], [0.875, 0.95])

    def test_ties_and_saturation(self):
        a = np.zeros((64, 2, 2, 2, 2))
        p = verifier._older(a)
        np.testing.assert_allclose(p[..., [0, 2, 3, 4, 5]], 0.5)
        a[..., 1] = 1
        np.testing.assert_allclose(verifier._older(a)[..., [0, 2, 5]], 0)
        np.testing.assert_allclose(
            verifier._prefer(np.array([0, 1e-10, 1.1e-10]), 0), [0.5, 0.5, 1]
        )

    def test_invalid_policy_and_metrics(self):
        dev, d, z, x, y = _example()
        x["older"][0, 0, 1, 1, 0, 3] = 1.0
        with self.assertRaisesRegex(AssertionError, "older"):
            verifier.verify(dev, d, z, x, y)
        x["older"][0, 0, 1, 1, 0, 3] = 0.5
        y["changed"][0, 1, 3] = 0.25
        with self.assertRaisesRegex(AssertionError, "changed"):
            verifier.verify(dev, d, z, x, y)
