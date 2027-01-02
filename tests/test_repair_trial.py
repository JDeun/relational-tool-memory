"""Synthetic geometry, calibration and purchase checks for actual repair trials."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_actions as actions
import rtm_repair_check as check
import rtm_repair_fit as fit
import rtm_repair_plan as plan
import rtm_repair_score as score
import torch


class Frozen:
    def __init__(self):
        torch.manual_seed(7)
        self.x = torch.randn(96, 2, 24)
        self.order = torch.tensor([1.0, -1.0])
        self.norm = torch.linalg.vector_norm(self.x, dim=-1)
        self.raw = self.read(self.x)[1]

    def read(self, x):
        h = x + x.tanh()
        return h, h[..., :2].double()


class Projection(unittest.TestCase):
    def test_sign_and_bound(self):
        h = np.zeros((24, 6, 2, 3))
        h[..., 0] = np.array([1, -1, 1, -3, 0, 0.25])[None, :, None]
        h[0] = 0
        h[..., 1] = [-3, 4]
        x = {"mlpInput": h.reshape(-1, 3)}
        index = np.arange(288).reshape(24, 6, 2)
        a = {"episode": np.ones((24, 4))}
        value = fit.memory(a, x, index)
        np.testing.assert_array_equal(value[:4, 1], 0)
        np.testing.assert_array_equal(value[4:8, 1], [1, -1, 0, 0.25])
        np.testing.assert_array_equal(value, -fit.memory(a, x, index, True))

    def test_train_and_repair(self):
        w = Frozen()
        signals = torch.rand(96, 2) * 2 - 1
        targets = (signals[:32, 0] > 0).float()
        directions, loss, _ = fit.train(w, signals, targets)
        _, values, _ = fit.external(w, signals, targets)
        self.assertEqual(values["outsideLoss"].shape, (48,))
        self.assertLess(loss[-1], loss[0])
        y, state, err, bound = fit.intervene(
            w, signals, -signals, directions, signals.clone()
        )
        self.assertEqual(y.shape, (6, 96, 2, 2))
        self.assertLessEqual(bound, 0.2)
        self.assertEqual(err, 0)
        np.testing.assert_array_equal(state[0], state[2])

    def test_calibration_is_blind_to_test_scores(self):
        rng = np.random.default_rng(8)
        target = np.arange(16) % 2
        x = rng.normal(size=(8, 96))
        x[0, 32:48] = target * 2 - 1
        x[1] = -x[0]
        s = plan.calibrate(x, target)
        self.assertGreater(s[0, 0], 0)
        self.assertEqual(s[1, 0], 0)
        x[:, 48:] = 10000
        np.testing.assert_array_equal(s, plan.calibrate(x, target))

    def test_execute_only_selected_probe(self):
        with patch.object(
            actions.data, "observe", side_effect=["failed", "", "", "", ""]
        ) as fn:
            fix, _, _ = actions.execute(
                None,
                np.array([3, 1, 0, 2]),
                np.full(4, 0.6),
                np.array([True, False, False, False]),
            )
            self.assertEqual(fn.call_count, 5)
            self.assertEqual(fn.call_args_list[0].args, (None, 1, 5, 0))
            np.testing.assert_array_equal(fix, [1, 0, 0, 0])

    def test_paired_cost(self):
        p = np.random.default_rng(7).random((2, 8, 12, 4))
        target = np.tile([True, True, False, False], (12, 1))
        far = np.tile([True, False, False, True], (12, 1))
        buy = plan.purchase(p)
        fixed = np.where(buy, target, p >= 0.5)
        actual = {"exact": fixed == target, "fix": (~fixed).astype(int)}
        v = {"prob": p, "buy": buy, "revision": np.zeros((2, 3, 12, 4))}
        z = score.evaluate(v, actual, target, far)
        np.testing.assert_allclose(
            z["cost"][..., 0].mean(-1), 1 - actual["exact"].mean((-2, -1)) + 0.05
        )
        for k, exp in check.verify(p, buy, actual["exact"], target, far).items():
            np.testing.assert_array_equal(z[k], exp)
