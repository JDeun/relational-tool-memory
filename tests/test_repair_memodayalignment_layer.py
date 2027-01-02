"""Synthetic observations for alignment, coefficient fitting and isolated routing."""

import math
import unittest

import numpy as np
import torch
from rtm_repair_memodayalignment_layer import Memory, Router, feature, fit, make_state

close = torch.testing.assert_close


def fixture():
    history = np.tile([[1, 6, 6], [4, 3, 3]], (8, 1, 1))
    history[[1, 6], :, 2] = history[[1, 6], :, 0]
    history[4, 0, 2] = 1
    changed = np.array([1, 1, 1, 0, 1, 1, 1, 0])
    actions = np.array([0, 1, 1])
    observed = np.array([[2, 5, 5], [5, 1, 5], [6, 0, 6]])
    return history, changed, actions, observed


class AlignmentTest(unittest.TestCase):
    def test_probe_count_sign_and_own_exclusion(self):
        args = fixture()
        x = torch.from_numpy(make_state(*args)).double()
        expected = x.new_tensor([2, -1, 3, 0, 0, 3, -3, 0])
        close(feature(x), expected, rtol=0, atol=0)
        args[-1][0, 2] = 2
        other = torch.from_numpy(make_state(*args)).double()
        close(feature(other), x.new_tensor([2, 1, 1, 0, 0, 1, -1, 0]), rtol=0, atol=0)

    def test_unchanged_conflicting_or_unqueried_policies_send_zero(self):
        history, changed, actions, observed = fixture()
        actions[:] = [3, 4, 3]
        x = torch.from_numpy(make_state(history, changed, actions, observed))
        close(feature(x), torch.zeros(8))
        empty = make_state(history, changed, actions[:0], observed[:0])
        close(feature(torch.from_numpy(empty)), torch.zeros(8))

    def test_bce_optimum_and_bounds(self):
        # All examples share the same logit, and three of four targets are B.
        base = np.full((2, 2), 0.375)
        f = np.ones_like(base)
        y = np.array([[1, 1], [1, 0]])
        result = fit(base, f, y)
        self.assertIsInstance(result, float)
        self.assertAlmostEqual(result, math.log(3) - 0.375, places=13)
        self.assertAlmostEqual(fit(-base, f, 1 - y), -result, places=13)
        self.assertEqual(fit(base, f, np.ones_like(y)), 4.0)
        self.assertEqual(fit(base, f, np.zeros_like(y)), -4.0)
        self.assertEqual(fit(base, f * 0, y), 0.0)

    def test_fit_with_both_feature_signs(self):
        base = torch.tensor([-0.5, 1.0, 0.0, 2.0, -1.0], dtype=torch.float64)
        f = torch.tensor([-2, 1, 0, 2, 1])
        target = torch.tensor([0, 1, 0, 0, 1])
        coefficient = fit(base, f, target)
        loss = torch.nn.functional.binary_cross_entropy_with_logits

        def objective(c):
            return loss(base + c * f.double(), target.double()).item()

        self.assertLess(objective(coefficient), objective(coefficient + 0.001))
        self.assertLess(objective(coefficient), objective(coefficient - 0.001))
        with self.assertRaises(ValueError):
            fit(base, f[1:], target)
        with self.assertRaises(ValueError):
            fit(base, f, target + 1)
        with self.assertRaises(ValueError):
            fit(base * float("nan"), f, target)


class RouterTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(108)
            self.net = Memory().eval()
        self.router = Router(self.net, 0.5)
        self.state = torch.from_numpy(make_state(*fixture()))

    def test_modes_snapshot_and_restore(self):
        with self.assertRaises(RuntimeError):
            self.router()
        x = self.state.clone()
        self.router.write(x)
        x.zero_()
        original = self.router()
        self.assertFalse(original.requires_grad)
        close(self.router("full"), self.net(self.state, "full"))
        close(self.router("off"), self.net(self.state, "off"))
        close(original, self.router("full") + 0.5 * feature(self.state))
        self.router.write(x)
        close(self.router(), torch.zeros(8))
        self.router.write(self.state.numpy())
        close(self.router(), original, rtol=0, atol=0)
        self.assertIn("coefficient", self.router.state_dict())
        self.assertIn("state", dict(self.router.named_buffers()))
        self.assertNotIn("state", self.router.state_dict())
        with self.assertRaises(ValueError):
            self.router("shuffled")

    def test_sign_equivariance_per_policy_and_group_isolation(self):
        x = self.state.expand(2, 3, 8, 5).clone()
        self.router.write(x)
        self.router.double()
        y = self.router()
        self.assertEqual(y.dtype, torch.float64)
        self.assertEqual(y.shape, (2, 3, 8))
        signs = torch.ones_like(y)
        signs[0, 1, [0, 1, 4]] = -1
        x[..., [0, 1, 4]] *= signs[..., None]
        self.router.write(x)
        close(self.router(), y * signs, rtol=0, atol=0)
        x[0, 1, 0, 4] *= -1
        self.router.write(x)
        difference = self.router() - y * signs
        active = torch.zeros((2, 3), dtype=torch.bool)
        active[0, 1] = True
        close(difference.ne(0).any(-1), active)
        self.router.write(self.state)
        self.assertEqual(self.router().shape, (8,))
