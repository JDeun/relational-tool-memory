"""Synthetic checks for held-out-family calibration and query-specific gaps."""

import unittest

import numpy as np
from rtm_repair_memogapcheck_features import features


def fixture():
    rng = np.random.default_rng(538)
    group, rules = divmod(rng.permutation(128), 8)
    states = np.stack([rng.permutation(8) for _ in range(256)])
    main, partner = rng.integers(2, size=(2, 256, 8))
    bits = np.stack(
        (main, main ^ (states >> 1 & 1), partner, partner ^ (states & 1), states >> 2),
        -1,
    )
    q, m, p = np.indices((2, 2, 2)).reshape(3, 8)
    table = np.stack([q, 1 - q, m, 1 - m, p, 1 - p, 1 ^ m ^ p, m ^ p])
    train = table[rules[:, None], states[:128]]
    choice = rng.integers(8, size=128)
    emb = rng.normal(size=(256, 17))
    emb[:128, :8] += np.eye(8)[rules]
    return (emb, bits, train, group, choice), rules, table


class TestGapFeatures(unittest.TestCase):
    def test_explicit_exclusion_and_gap(self):
        args, rules, table = fixture()
        emb, _, _, group, choice = args
        got = features(*args)
        self.assertEqual(set(got), {"loss", "beta", "gap"})
        for name, shape in (("loss", (10,)), ("beta", ()), ("gap", (128,))):
            self.assertEqual(got[name].shape, shape)
            self.assertEqual(got[name].dtype, np.float64)
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        x -= x[:128].mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        scales = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256])
        losses = []
        for i in range(128):
            cos = x[:128] @ x[i]
            maxima = [max(cos[(rules == j) & (group != group[i])]) for j in range(8)]
            logits = np.outer(scales, maxima)
            losses.append(np.logaddexp.reduce(logits, axis=1) - logits[:, rules[i]])
            similarities = x[:128] @ x[i + 128]
            marked = table[rules, choice[i]]
            expected = abs(
                max(similarities[marked == 0]) - max(similarities[marked == 1])
            )
            self.assertAlmostEqual(got["gap"][i], expected, places=13)
        loss = np.mean(losses, axis=0)
        np.testing.assert_allclose(got["loss"], loss, atol=1e-12, rtol=0)
        self.assertEqual(
            got["beta"], scales[np.flatnonzero(loss <= loss.min() + 1e-12)[0]]
        )

    def test_constant_vectors_and_first_near_minimum(self):
        args, rules, _ = fixture()
        emb = args[0]
        emb.fill(1)
        result = features(*args)
        np.testing.assert_allclose(result["loss"], np.log(8))
        np.testing.assert_array_equal(result["gap"], 0)
        self.assertEqual(result["beta"], 0)
        # Perfectly separated rule centroids produce a saturated tail.
        vectors = np.tile(np.eye(8)[rules], (2, 1))
        result = features(vectors, *args[1:])
        np.testing.assert_allclose(result["gap"], 8 / 7, atol=1e-12, rtol=0)
        self.assertEqual(result["beta"], 32)

    def test_training_scale_independent_of_test_and_state_order(self):
        args, _, _ = fixture()
        emb, bits, train, group, choice = args
        out = features(*args)
        changed = emb.copy()
        changed[128:] = -changed[128:]
        second = features(changed, bits, train, group, choice ^ 5)
        for k in ("loss", "beta"):
            np.testing.assert_array_equal(out[k], second[k])
        self.assertTrue(np.any(out["gap"] != second["gap"]))
        perm = np.random.default_rng(303).permutation(8)
        altered = features(
            emb, bits[:, perm], train[:, perm], group.astype(np.uint8), choice
        )
        for k in out:
            np.testing.assert_array_equal(out[k], altered[k])

    def test_reject_duplicate_rule_within_one_family(self):
        args, rules, _ = fixture()
        g = args[3]
        i = np.flatnonzero((rules != rules[0]) & (g != g[0]))[0]
        g[0], g[i] = g[i], g[0]
        with self.assertRaisesRegex(ValueError, "training family"):
            features(*args)

    def test_invalid_inputs(self):
        args, _, _ = fixture()
        for i, value in (
            (0, np.full((256, 4), np.nan)),
            (1, args[1][:128]),
            (2, args[2] + 1),
            (3, args[3].astype(float)),
            (4, args[4] + 8),
        ):
            bad = list(args)
            bad[i] = value
            with self.subTest(i=i), self.assertRaises(ValueError):
                features(*bad)
