import unittest

import numpy as np
import rtm_repair_orientfit_validate as audit


def _fit_coeffs(width):
    # Half the signed training rows are all ones and half are all zeros.
    # Symmetry reduces the optimum to one scalar.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 + np.exp(width * mid)) * 0.005 * mid < 0.5:
            lo = mid
        else:
            hi = mid
    return np.full(width, mid)


def _fixture():
    alpha, beta = _fit_coeffs(12), _fit_coeffs(20)
    signs = np.tile([1, -1], 20)
    train = np.zeros((2, 8, 4, 40, 40))
    train[0] = np.outer(signs, signs)
    fit = {"gram": train, "alpha": alpha, "beta": beta}

    # Exact one-dimensional embeddings. Opposite input directions cancel
    # completely when pooled, while agreeing directions give unit projections.
    direction = np.random.default_rng(73).choice([-1.0, 1.0], size=(8, 20, 4))
    values = np.repeat(direction, 2, axis=1) * signs[None, :, None]
    gram = np.einsum("gic,gjc->gcij", values, values)
    i, j = np.triu_indices(20, k=1)
    alignment = direction[:, i] * direction[:, j]
    agreement = alignment.sum(-1)
    orient = np.repeat(np.sign(agreement)[..., None], 4, axis=-1).astype(np.int8)
    evidence = np.tile(alignment, (1, 1, 3))
    probability = np.where(agreement > 0, 0.9, np.where(agreement < 0, 0.1, 0.5))
    predicted = 1 / (1 + np.exp(-3 * alpha[0] * agreement))
    x = np.empty((8, 190, 36, 4))
    for p, (left, right) in enumerate(zip(i, j, strict=True)):
        others = np.delete(direction, [left, right], axis=1)
        center = (direction[:, left] + direction[:, right]) / 2
        x[:, p, ::2] = others * center[:, None]
        x[:, p, 1::2] = -x[:, p, ::2]
    ticket = np.repeat(np.sign(x.sum(-1))[..., None], 6, axis=-1).astype(np.int8)
    return fit, {
        "gram": gram,
        "evidence": evidence,
        "x": x,
        "orient": orient,
        "ticket": ticket,
        "prob": np.stack([probability, predicted], axis=-1),
    }


class ValidateFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit, cls.summary = _fixture()

    def test_exact_optimum_and_metrics(self):
        errors = audit.validate(self.fit, self.summary)
        self.assertEqual(errors.shape, (5,))
        self.assertEqual(errors.dtype, np.float64)
        self.assertLess(errors.max(), 1e-12)

    def test_gradients_checked_on_both_tables(self):
        for field in ("alpha", "beta"):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, field + " gradient"),
            ):
                # A coefficient transfer leaves predictions on the zero
                # validation table unchanged but violates stationarity.
                coef = self.fit[field].copy()
                coef[0] += 0.02
                coef[1] -= 0.02
                empty = {key: np.zeros_like(x) for key, x in self.summary.items()}
                empty["prob"][:] = 0.5
                audit.validate({**self.fit, field: coef}, empty)
        swapped = self.fit["gram"][::-1].copy()
        np.testing.assert_allclose(
            audit.validate({**self.fit, "gram": swapped}, self.summary), 0, atol=1e-12
        )

    def test_votes_fail_with_locations(self):
        for key, at in (("ticket", (4, 78, 21, 3)), ("orient", (0, 189, 2))):
            with self.subTest(field=key), self.assertRaises(ValueError) as caught:
                wrong = self.summary[key].copy()
                wrong[at] = 1 if wrong[at] != 1 else 0
                audit.validate(self.fit, {**self.summary, key: wrong})
            self.assertIn(f"{key}{at}", str(caught.exception))
            self.assertIn("raw", str(caught.exception))

    def test_metric_mismatch(self):
        for key in ("evidence", "x", "prob"):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                wrong = self.summary[key].copy()
                wrong.flat[16] += 2e-8
                audit.validate(self.fit, {**self.summary, key: wrong})

    def test_weighted_weak_and_hybrid(self):
        evidence = np.zeros((1, 2, 12))
        evidence[..., 0] = [0.25, 0]
        design = np.zeros((1, 2, 3, 20))
        design[0, :, :, :4] = [
            [0.01, -0.8, -0.1, 0],
            [0.3, 0.9, -0.1, 0.7],
            [1e-12, -1e-12, 2e-12, 0],
        ]
        orient, ticket, prob = audit._predictions(
            evidence, design, np.zeros(12), np.zeros(20)
        )
        np.testing.assert_array_equal(orient[0, :, 0], [1, 0])
        np.testing.assert_allclose(prob[0, :, 0], [0.65, 0.5])
        expected = [
            [[-1, -1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0]],
            [[-1, -1, 0, 0, -1, 0], [1, 1, 0, 1, 1, 0], [1, 1, 0, 0, 0, 0]],
        ]
        np.testing.assert_array_equal(
            np.where(abs(ticket[0]) > 1e-12, np.sign(ticket[0]), 0), expected
        )
