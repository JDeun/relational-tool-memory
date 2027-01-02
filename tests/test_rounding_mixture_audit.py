"""R5779 audit from completed ledgers only, without next-event test outcomes."""

import hashlib
import unittest

import numpy as np
import test_rounding_reliability_audit as policy

SAVED = policy.ROOT / "rtm-autoresearch-5779-rounding-mixture.npz"
SEEDS = (57791, 57792, 57793)


def _posterior(bits, theta, mixture):
    # Each row starts with the likelihood of all zeroes. A one replaces its
    # Bernoulli failure factor by the corresponding success factor.
    log_odds = np.log(theta / (1 - theta))
    log_joint = bits @ log_odds.T
    log_joint += np.log(mixture) + np.log1p(-theta).sum(axis=1)
    log_joint -= log_joint.max(axis=1, keepdims=True)
    weights = np.exp(log_joint)
    return weights / weights.sum(axis=1, keepdims=True)


def _fit(train, seed, prefix, *, k=13, steps=60):
    n = len(train)
    init = np.random.default_rng(seed).choice(n, k, replace=False)
    bits = np.ascontiguousarray(train[:, :-1] if prefix else train, dtype=np.float64)
    theta = np.where(bits[init], 0.90, 0.25)
    mixture = np.full(k, 1 / k)
    for _ in range(steps):
        r = _posterior(bits, theta, mixture)
        counts = r.sum(axis=0)
        theta = (1 + r.T @ bits) / (2 + counts[:, None])
        mixture = (1 + counts) / (n + k)
    if prefix:
        # Recompute with the final parameters. Never use the held-back bit to
        # infer membership, even when estimating the last component coordinate.
        r = _posterior(bits, theta, mixture)
        last = (1 + r.T @ train[:, -1]) / (2 + r.sum(axis=0))
        theta = np.column_stack((theta, last))
    return theta, mixture


def _predict(bits, permutation, components, mixtures):
    joint, prefix = components
    p = _posterior(bits, joint[:, :-1], mixtures[0])
    reordered = np.take_along_axis(bits, permutation, axis=1)
    shuffled = _posterior(reordered, joint[:, :-1], mixtures[0])
    partial = _posterior(bits, prefix[:, :-1], mixtures[1])
    return p, np.stack(
        (
            p @ joint[:, -1],
            np.full(len(bits), mixtures[0] @ joint[:, -1]),
            shuffled @ joint[:, -1],
            partial @ prefix[:, -1],
        )
    )


class TestMixtureReference(unittest.TestCase):
    def test_em_against_probability_products(self):
        x = np.array([[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 0, 1]], dtype=np.uint8)
        init = np.random.default_rng(23).choice(4, 2, replace=False)
        theta = np.where(x[init], 0.90, 0.25)
        pi = np.full(2, 0.5)
        for _ in range(3):
            likelihood = np.prod(np.where(x[:, None], theta, 1 - theta), axis=-1)
            r = likelihood * pi
            r /= r.sum(1, keepdims=True)
            pi = (1 + r.sum(0)) / 6
            for j, weights in enumerate(r.T):
                for t in range(3):
                    theta[j, t] = (1 + weights[x[:, t] == 1].sum()) / (
                        2 + weights.sum()
                    )
        observed, mixture = _fit(x, 23, False, k=2, steps=3)
        np.testing.assert_allclose(observed, theta, rtol=0, atol=1e-14)
        np.testing.assert_allclose(mixture, pi, rtol=0, atol=1e-14)

    def test_prefix_excludes_future_bit(self):
        x = np.random.default_rng(12).integers(2, size=(24, 8), dtype=np.uint8)
        a, pi = _fit(x, 2, True)
        x[:, -1] ^= 1
        b, pj = _fit(x, 2, True)
        np.testing.assert_array_equal(a[:, :-1], b[:, :-1])
        np.testing.assert_array_equal(pi, pj)
        np.testing.assert_allclose(a[:, -1] + b[:, -1], 1, rtol=0, atol=1e-14)

    def test_arms_and_permutation(self):
        joint = np.array([[0.8, 0.3, 0.7], [0.2, 0.6, 0.1]])
        prefix = joint.copy()
        prefix[:, -1] = 0.5
        rows = np.array([[1, 0], [0, 1]])
        r, p = _predict(rows, rows, (joint, prefix), np.full((2, 2), 0.5))
        np.testing.assert_allclose(r[0], [0.56 / 0.64, 0.08 / 0.64])
        np.testing.assert_allclose(p[0], r @ joint[:, -1])
        np.testing.assert_allclose(p[1], 0.4)
        np.testing.assert_allclose(p[2], p[0, 1])
        np.testing.assert_allclose(p[3], 0.5)


class TestMixtureArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SAVED.is_file():
            raise unittest.SkipTest("R5779 archive not yet available")
        if hashlib.sha256(policy.DEV.read_bytes()).hexdigest() != policy.DEV_SHA:
            raise AssertionError("R5768 development archive changed")
        with np.load(policy.DEV, allow_pickle=False) as f:
            cls.codes = f["bits"][:, f["fixed"]]
            cls.costs = policy._costs(f["bits"])
        with np.load(SAVED, allow_pickle=False) as f:
            cls.v = {
                k: f[k]
                for k in (
                    "train",
                    "x",
                    "badX",
                    "restoredX",
                    "permutation",
                    "component",
                    "mixture",
                    "posterior",
                    "badPosterior",
                    "restoredPosterior",
                    "probabilities",
                    "badProbabilities",
                    "restoredProbabilities",
                    "choices",
                    "badChoices",
                    "restoredChoices",
                    "policyCosts",
                )
            }

    def test_observations(self):
        v = self.v
        codes = self.codes @ np.array([8, 4, 2, 1])
        for key in ("train", "x", "badX", "restoredX"):
            x = v[key]
            self.assertEqual(
                x.shape, (8192, 33, 9) if key == "train" else (2048, 32, 9)
            )
            self.assertEqual(x.dtype, np.uint8)
            self.assertTrue((x <= 1).all())
            pair = x[..., :8].reshape(*x.shape[:2], 2, 4) @ np.array([8, 4, 2, 1])
            self.assertTrue(np.isin(pair, codes).all())
            np.testing.assert_array_equal(x[..., 8], pair[..., 0] == pair[..., 1])
        past = {r.tobytes() for r in v["train"][:, :32]}
        self.assertTrue(past.isdisjoint(r.tobytes() for r in v["x"]))
        np.testing.assert_array_equal(v["badX"][:, :-1], v["x"][:, :-1])
        np.testing.assert_array_equal(v["badX"][:, -1, :4], v["x"][:, -1, :4])
        np.testing.assert_array_equal(v["badX"][:, -1, 8], 1 - v["x"][:, -1, 8])
        np.testing.assert_array_equal(v["x"], v["restoredX"])
        rng = np.random.default_rng(577903)
        self.assertIn(v["permutation"].dtype.kind, "iu")
        np.testing.assert_array_equal(
            v["permutation"], [rng.permutation(32) for _ in range(2048)]
        )

    def test_training_only_replay(self):
        v = self.v
        self.assertEqual(v["component"].shape, (3, 2, 13, 33))
        self.assertEqual(v["mixture"].shape, (3, 2, 13))
        for key in ("component", "mixture"):
            self.assertEqual(v[key].dtype, np.float64)
            self.assertTrue(((v[key] > 0) & (v[key] < 1)).all())
        for i, seed in enumerate(SEEDS):
            for j in range(2):
                theta, pi = _fit(v["train"][..., 8], seed, prefix=bool(j))
                np.testing.assert_allclose(
                    v["component"][i, j], theta, rtol=0, atol=1e-8
                )
                np.testing.assert_allclose(v["mixture"][i, j], pi, rtol=0, atol=1e-8)

    def test_frozen_decisions_and_restoration(self):
        v = self.v
        np.testing.assert_allclose(v["policyCosts"], self.costs, rtol=0, atol=1e-12)
        for x, post, prob, action in (
            ("x", "posterior", "probabilities", "choices"),
            ("badX", "badPosterior", "badProbabilities", "badChoices"),
            (
                "restoredX",
                "restoredPosterior",
                "restoredProbabilities",
                "restoredChoices",
            ),
        ):
            self.assertEqual(v[post].shape, (3, 2048, 13))
            self.assertEqual(v[post].dtype, np.float64)
            self.assertEqual(v[prob][:, :4].shape, (3, 4, 2048))
            self.assertEqual(v[action].shape, v[prob].shape)
            self.assertIn(v[action].dtype.kind, "iu")
            for i in range(3):
                r, p = _predict(
                    v[x][..., 8], v["permutation"], v["component"][i], v["mixture"][i]
                )
                np.testing.assert_allclose(v[post][i], r, rtol=0, atol=1e-10)
                np.testing.assert_allclose(v[prob][i, :4], p, rtol=0, atol=1e-10)
                np.testing.assert_array_equal(
                    v[action][i, :4], policy._choose(p, self.costs)
                )
                np.testing.assert_array_equal(
                    v[action][i, :4], policy._choose(v[prob][i, :4], v["policyCosts"])
                )
        delta = np.abs(v["badProbabilities"][:, 0] - v["probabilities"][:, 0])
        self.assertTrue((delta.max(axis=1) > 1e-8).all())
        np.testing.assert_allclose(
            v["restoredPosterior"], v["posterior"], rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            v["restoredProbabilities"][:, :4],
            v["probabilities"][:, :4],
            rtol=0,
            atol=1e-8,
        )
        np.testing.assert_array_equal(v["restoredChoices"][:, :4], v["choices"][:, :4])
