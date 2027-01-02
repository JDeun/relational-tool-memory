"""Synthetic tests for R5655–56. No model or research archives are loaded."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_writer_fit as m
import torch


class Fake:
    def __init__(self):
        self.calls = []

    def features(self, z, kind):
        self.calls.append((kind, len(z)))
        a, b = z.unbind(-1)
        return torch.cat((a * b, a + b if kind == "hidden" else a - b), dim=1)


class WriterFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(159)
        self.grid = m.replay.grid()
        self.params = [
            torch.tensor(rng.normal(0, 0.1, shape), dtype=torch.float64)
            for shape in m.SHAPES
        ]
        self.counts = np.zeros(len(self.grid), np.int64)
        self.counts[np.linspace(0, len(self.grid) - 1, 32).astype(int)] = 96
        self.initial = np.full((len(self.grid), 8), np.nan)
        self.initial[self.counts > 0] = rng.uniform(-1, 1, (32, 8))
        self.targets = np.full(len(self.grid), np.nan)
        self.targets[self.counts > 0] = rng.uniform(0.01, 0.99, 32)
        self.theta = rng.normal(0, 1, 9)

    def args(self):
        return (
            self.params,
            self.grid,
            self.initial,
            self.counts,
            self.targets,
            self.theta,
        )

    def test_first_objective_and_gradient(self):
        _, history, order = m.train(Fake(), "hidden", 1, *self.args())
        idx = order[0]
        current = m.core.start(32)
        params = [p.clone().requires_grad_() for p in self.params[:3]]
        head = torch.tensor(self.theta, requires_grad=True)
        for j, n in enumerate((32, 8, 8)):
            x = m.core.features(torch.full((32,), n), self.grid[idx, j], j)
            current, _ = m.core.advance(Fake(), params, "hidden", current, x)
        risk = current @ head[:-1] + head[-1]
        target = torch.logit(torch.from_numpy(self.targets[idx]))
        risk_loss = ((risk - target) ** 2).mean()
        delta = current - torch.from_numpy(self.initial[idx])
        timing_loss = ((delta @ self.params[3][:, 1:]) ** 2).mean()
        loss = risk_loss + 0.1 * timing_loss
        loss.backward()
        norm = torch.cat([p.grad.flatten() for p in (*params, head)]).norm()
        expected = [float(v.detach()) for v in (risk_loss, timing_loss, loss, norm)]
        np.testing.assert_allclose(history[0], expected, rtol=1e-12, atol=1e-12)
        self.assertGreater(history[0, 3], 1)

    def test_all_arms_same_order_and_frozen_timing_columns(self):
        params = [p.clone() for p in self.params]
        inputs = [self.grid.clone(), *[x.copy() for x in self.args()[2:]]]
        indices = np.repeat(np.arange(2673), self.counts)
        expected = np.random.default_rng([5655, 2]).permutation(indices)
        for kind in m.core.TRAIN:
            fake = Fake()
            with torch.no_grad():
                trained, history, order = m.train(fake, kind, 2, *self.args())
            self.assertEqual(len(trained), 5)
            self.assertEqual(history.shape, (96, 4))
            self.assertEqual(history.dtype, np.float64)
            self.assertEqual(order.dtype, np.int64)
            np.testing.assert_array_equal(order, expected.reshape(96, 32))
            np.testing.assert_allclose(
                history[:, 2], history[:, 0] + 0.1 * history[:, 1]
            )
            if kind in ("hidden", "preMLP"):
                self.assertEqual(fake.calls, [(kind, 32)] * (96 * 3))
            else:
                self.assertFalse(fake.calls)
            for i, v in enumerate(trained):
                self.assertEqual(v.dtype, torch.float64)
                self.assertFalse(v.requires_grad)
                self.assertEqual(v.shape, params[i].shape)
                self.assertNotEqual(v.data_ptr(), self.params[i].data_ptr())
                torch.testing.assert_close(self.params[i], params[i], atol=0, rtol=0)
                if i < 3:
                    self.assertEqual(torch.equal(v, params[i]), kind == "off" and i < 2)
                else:
                    torch.testing.assert_close(
                        v[..., 1:], params[i][..., 1:], atol=0, rtol=0
                    )
            self.assertFalse(
                torch.equal(trained[3][:, 0], torch.from_numpy(self.theta[:8]))
            )
            self.assertNotEqual(float(trained[4][0]), self.theta[8])
        for x, y in zip(self.args()[1:], inputs, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_repeatability_and_no_held_targets(self):
        first = m.train(Fake(), "off", 0, *self.args())
        self.initial[self.counts == 0] = 1e5
        self.targets[self.counts == 0] = 1
        second = m.train(Fake(), "off", 0, *self.args())
        torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
        np.testing.assert_array_equal(first[1], second[1])
        np.testing.assert_array_equal(first[2], second[2])

    def test_reject_bad_inputs(self):
        for kind in ("reset", "cut", "invalid"):
            with self.assertRaises(ValueError):
                m.train(Fake(), kind, 0, *self.args())
        for index, bad in (
            (1, self.grid.flip(0)),
            (2, self.initial[:, :-1]),
            (3, self.counts * 0),
            (3, self.counts.astype(float)),
            (4, self.targets * 0),
            (5, self.theta[:-1]),
        ):
            args = list(self.args())
            args[index] = bad
            with self.assertRaises(ValueError):
                m.train(Fake(), "direct", 0, *args)
