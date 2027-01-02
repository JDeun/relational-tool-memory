"""Synthetic checks of paired residual amplification and its linearity limit."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_pair import enhance
    from rtm_repair_memodaydory_residual import amplify


@unittest.skipIf(torch is None, "requires torch")
class ResidualAmplification(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(735)
        self.shape = (4, 8, 4, 2)

    def test_linear_projection_with_intercept(self):
        # Dyadic features make both float32 projections exact. The two base
        # margins differ, so scaling the full output would give another answer.
        base = self.rng.integers(-5, 6, (8, 4, 2)).astype(np.float32)
        base[..., 1] = base[..., 0] + 0.75
        scores = np.stack([base] * 4)
        expected = []
        for arm in (1, 2):
            x = self.rng.integers(-7, 8, (64, 9)).astype(np.float32) / 8
            x[:, -1] = 1
            w = self.rng.integers(-4, 5, 9).astype(np.float32) / 4
            w[-1] = 1.25 if arm == 1 else -0.75
            scores[arm] += (x @ w).reshape(base.shape)
            stronger = enhance(torch.from_numpy(x)).numpy()
            expected.append(base + (stronger @ w).reshape(base.shape))
        actual = amplify(scores)
        self.assertEqual(actual.shape, (3, 8, 4, 2))
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_array_equal(actual[:2], np.stack(expected))
        np.testing.assert_array_equal(actual[2], base)
        naive = enhance(torch.from_numpy(scores[1].reshape(64, 1))).numpy()
        self.assertFalse(np.array_equal(naive.reshape(base.shape), actual[0]))

    def test_zero_and_common_shifts(self):
        base = self.rng.normal(size=self.shape[1:]).astype(np.float32)
        untuned = np.stack([base] * 4)
        np.testing.assert_array_equal(amplify(untuned), untuned[1:])
        common = np.round(untuned * 8) / 8
        common[1:] += np.array([1.0, -3.5, 0.125])[:, None, None, None]
        np.testing.assert_array_equal(amplify(common), common[1:])

    def test_order_and_pair_sum(self):
        scores = self.rng.normal(size=self.shape).astype(np.float32)
        before = scores.copy()
        result = amplify(scores)
        np.testing.assert_array_equal(before, scores)
        np.testing.assert_array_equal(result.sum(-1), scores[1:].sum(-1, dtype=float))
        np.testing.assert_array_equal(amplify(scores[..., ::-1]), result[..., ::-1])
        np.testing.assert_array_equal(amplify(scores[:, ::-1]), result[:, ::-1])

    def test_promote_before_subtracting(self):
        scores = np.zeros(self.shape, np.float32)
        limit = float(np.finfo(np.float32).max)
        scores[0] = [limit, -limit]
        scores[1:] = -scores[0]
        with np.errstate(over="raise"):
            out = amplify(scores)
        np.testing.assert_array_equal(out[..., 0], -3 * limit)
        np.testing.assert_array_equal(out[..., 1], 3 * limit)

    def test_error_bound_and_attainment(self):
        scores = self.rng.integers(-8, 9, self.shape).astype(np.float32) / 16
        for noise in (
            self.rng.integers(-4, 5, self.shape).astype(np.float32) / 1024,
            np.broadcast_to(
                np.array([[1, -1], [-2, 2], [-3, 3], [-4, 4]], np.float32)[
                    :, None, None, :
                ]
                / 1024,
                self.shape,
            ),
        ):
            errors = np.abs(amplify(scores + noise) - amplify(scores))
            maximum = np.abs(noise).max(axis=(1, 2, 3))
            bound = 2 * maximum[1:] + maximum[0]
            self.assertTrue((errors <= bound[:, None, None, None]).all())
        np.testing.assert_array_equal(errors.max(axis=(1, 2, 3)), bound)

    def test_capped_rtm_is_not_linear(self):
        # The norm cap is one. An uncapped write of magnitude 0.75 doubles
        # to 1.5 under the feature change. The physical write saturates at 1.
        state = torch.zeros((64, 3, 4))
        state[:, 2, 0] = 20
        pos = core.positions(torch.tensor([[2, 0, 1]] * 64))
        x = torch.tensor([[0.75, 1.0], [-0.75, 1.0]] * 32)
        weights = (torch.tensor([[1.0], [0.0]]), torch.tensor([[0.0, 1.0, 0.0, 0.0]]))

        def read(features):
            delta = core.writer(state, pos, features, weights)
            return delta[:, 1].numpy().reshape(8, 4, 2)

        scores = np.zeros(self.shape, np.float32)
        scores[3] = read(x)
        physical = read(enhance(x))
        predicted = amplify(scores)[2]
        np.testing.assert_array_equal(abs(physical), 1.0)
        np.testing.assert_array_equal(abs(predicted), 1.5)
        np.testing.assert_array_equal(abs(physical - predicted), 0.5)

    def test_invalid(self):
        clean = np.zeros(self.shape, dtype=np.float32)
        for a in (
            clean.astype(float),
            clean[:3],
            clean[:, :, :, 0],
            clean.swapaxes(1, 2),
        ):
            with self.subTest(shape=a.shape), self.assertRaises(ValueError):
                amplify(a)
        for value in (np.nan, np.inf, -np.inf):
            damaged = clean.copy()
            damaged[0, 0, 0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                amplify(damaged)

    def test_independent_check(self):
        from unittest.mock import patch

        from rtm_repair_memodaydory_residual import evaluate
        from rtm_repair_memodaydory_residualcheck import check

        # Independent assignment for synthetic endpoints only.
        original = self.rng.standard_normal((7, 8, 4, 2)).astype(np.float32)
        original[4:6] = amplify(original[:4])[:2]
        current = np.stack([original[:4]] * 2)
        current[1, 2, 0, 0, 0] += 1
        amended = np.stack([amplify(a) for a in (original[:4], *current)])
        seed = 7356
        factory = np.random.default_rng
        rng = factory(seed)
        design = (
            rng.permutation(np.arange(8) // 4),
            rng.integers(2, size=(8, 2)),
            rng.permutation(32).reshape(8, 4),
        )
        metrics = evaluate(original, current, amended, design)
        with patch("numpy.random.default_rng", side_effect=lambda _: factory(seed)):
            proof = check(original, current, amended, metrics)
            self.assertTrue(proof["reproduced"])
            self.assertEqual(proof["matchedDirect"], [True, False])
            metrics["hits"][0, 0] += 1
            with self.assertRaises(AssertionError):
                check(original, current, amended, metrics)
