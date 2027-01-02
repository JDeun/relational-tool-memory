import unittest

import numpy as np
import rtm_lib_net as net


class LinkForecastTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(510109902)
        self.x = self.rng.normal(size=(4, 5, 8))
        self.r = self.rng.normal(size=(4, 5, 3, 12))
        self.valid = np.array(
            [[1, 0, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 1, 1, 0]],
            dtype=bool,
        )
        self.labels = np.zeros((4, 5))
        self.labels[0, 0] = self.labels[1, 2] = 1
        self.labels[3, 1:3] = 0.5
        self.args = (self.x, self.r, self.valid, self.labels)

    def test_derivatives(self):
        for mode in net.MODES:
            params = net._init(510109903, mode)
            _, gradients = net._loss_grad(params, *self.args, mode)
            for i, p in enumerate(params):
                with self.subTest(mode=mode, parameter=i):
                    direction = self.rng.normal(size=p.shape)
                    eps = 1e-5
                    values = []
                    for sign in (1.0, -1.0):
                        perturbed = params.copy()
                        perturbed[i] = p + sign * eps * direction
                        loss, _ = net._loss_grad(perturbed, *self.args, mode)
                        values.append(loss)
                    numeric = (values[0] - values[1]) / (2 * eps)
                    analytic = float((gradients[i] * direction).sum())
                    self.assertAlmostEqual(numeric, analytic, places=7)

    def test_shared_initialization_and_interventions(self):
        params = net._init(510109903, "inside")
        self.assertEqual(sum(p.size for p in params), 240)
        for control in ("removed", "late"):
            for p, q in zip(params, net._init(510109903, control), strict=True):
                np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(
            net.predict(params, self.x, self.r, "inside", sign=0),
            net.predict(params, self.x, self.r, "removed"),
        )
        for sign in (-1, 0, 1):
            np.testing.assert_allclose(
                net.predict(params, self.x, self.r, "inside", sign=sign),
                net.reference(params, self.x, sign * self.r),
                atol=1e-12,
                rtol=1e-12,
            )

    def test_mask_and_empty_event(self):
        params = net._init(510109903, "linear")
        loss, grad = net._loss_grad(params, *self.args, "linear")
        self.x[~self.valid] = 1e5
        self.r[~self.valid] = -1e5
        changed, changed_grad = net._loss_grad(params, *self.args, "linear")
        self.assertAlmostEqual(loss, changed, places=13)
        np.testing.assert_allclose(grad[0], changed_grad[0], atol=1e-13)
        keep = self.labels.any(axis=1)
        reduced = tuple(a[keep] for a in self.args)
        new, _ = net._loss_grad(params, *reduced, "linear")
        self.assertAlmostEqual(new, loss, places=13)

    def test_loss_trace_and_external_reference(self):
        for mode in net.MODES:
            state, losses = net.fit(*self.args, 510109903, mode)
            after, _ = net._loss_grad(state, *self.args, mode)
            self.assertEqual(after, losses[-1])
            self.assertLess(losses[-1], losses[0])
            if mode == "inside":
                pred = net.predict(state, self.x, self.r, mode)
                np.testing.assert_allclose(
                    pred, net.reference(state, self.x, self.r), atol=1e-12
                )

    def test_masked_label_is_rejected(self):
        self.valid[0, 0] = False
        with self.assertRaises(ValueError):
            net.fit(*self.args, 510109903, "inside")
