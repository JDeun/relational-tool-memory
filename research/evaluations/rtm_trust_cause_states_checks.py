"""Check supervision timing and the distinction between outcome and state losses."""

import unittest

import numpy as np
import rtm_trust_cause_states_score as study
import torch


class StateChecks(unittest.TestCase):
    def test_unseen_cause(self):
        phase = np.zeros((2, 2, 5), int)
        phase[0] = [[0, 1, 1, 3, 3], [0, 2, 2, 4, 4]]
        visible = np.array([[False, False, True, True, True], [False] * 5])
        p = study.fit.targets(visible, phase)
        np.testing.assert_array_equal(p[0, :, 1], [[0, 0.5, 0.5, 0]] * 2)
        np.testing.assert_array_equal(p[0, :, 2], np.eye(4)[1:3])
        np.testing.assert_array_equal(p[0, :, 3], [[0, 0, 0, 1]] * 2)
        np.testing.assert_array_equal(p[1, :, :, 0], np.ones((2, 5)))
        np.testing.assert_array_equal(
            study.fit.targets(visible, phase[:, ::-1]), p[:, ::-1]
        )

    def test_state_error(self):
        ph = np.arange(4096).reshape(4, 2, 8, 64) % 5
        p = np.eye(4)[np.minimum(ph, 3)]
        wrong = np.roll(p, 1, -1)
        states = dict.fromkeys(
            ("old_internal", "no_relation", "direct", "mixed"), wrong
        )
        got = study.cause_metrics(states | {"internal": p}, ph, np.ones((12, 64)))
        for key in ("all", *study.score.NAMES):
            self.assertEqual(got["brier"]["internal"][key], 0.0)
            self.assertEqual(got["vs"]["direct"][key]["gain"], 2.0)

    def test_auxiliary_gradient(self):
        z = torch.zeros((3, 4), dtype=torch.float64, requires_grad=True)
        p = z.softmax(-1)
        target = z.new_tensor([[0, 0.5, 0.5, 0]] * 3)
        pred = p.unsqueeze(-1) * z.new_tensor([0.5, 0.5])
        tool = (pred[:, :, 1].sum(1) - 1).square().mean()
        self.assertTrue((torch.autograd.grad(tool, z, retain_graph=True)[0] == 0).all())
        state = (pred.sum(-1) - target).square().sum(1).mean()
        (tool + 0.25 * state).backward()
        self.assertTrue((z.grad[:, 1:3] < 0).all())
        self.assertTrue((z.grad[:, 0] > 0).all())
