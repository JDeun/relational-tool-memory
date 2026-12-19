"""No later request can change the initial delegation or retroactively consume a reply."""

import unittest

import numpy as np
import rtm_trust_receipt_delegate as policy
import torch


class TestDelegate(unittest.TestCase):
    def test_later(self):
        v = torch.tensor(
            [
                [[0.005, 0.005], [0.2, 0.3], [0.3, 0.2]],
                [[0.0, 0.0], [0.0, 0.001], [0.00001, 0.0002]],
                [[0.0, 0.0], [0.006, 0.003], [0.002, 0.23]],
            ],
            dtype=torch.float64,
        )
        a, b = policy.choose(v, torch.zeros_like(v[:, 0]))
        self.assertEqual(a.tolist(), [0, 2, 2])
        self.assertEqual(b.tolist(), [[0, 0], [2, 1], [1, 0]])
        self.assertTrue(torch.equal(b, policy.direct(v)))
        c = torch.arange(18).reshape(3, 3, 2)
        self.assertEqual(
            policy.costs(v, c).tolist(), [[0, 1, 0], [6, 7, 11], [12, 13, 14]]
        )
        v[:, 1:] = 0.1
        aa, bb = policy.choose(v, torch.zeros_like(v[:, 0]))
        self.assertTrue(torch.equal(a, aa))
        self.assertEqual(bb.tolist(), [[0, 0], [1, 0], [1, 0]])
        forks = policy.scope.plan.paths(
            np.zeros((3, 3)), np.ones((3, 3, 2, 2)), b.numpy()
        )
        np.testing.assert_array_equal(forks[:, :, 0], [[1, 1, 1], [0, 0, 1], [0, 1, 1]])

    def test_gradient(self):
        vals = torch.tensor([[0.006, 0.003], [0.001, 0.01]], dtype=torch.double)
        costs = torch.tensor([[0.2, 0.25, 0.23], [0.1, 0.11, 0.11]], dtype=torch.double)
        s = torch.tensor(
            [[0.2, 0.1], [0.11, 0.22]], dtype=torch.double, requires_grad=True
        )
        self.assertTrue(
            torch.autograd.gradcheck(lambda m: policy.loss(vals, m, costs), (s,))
        )
        torch.testing.assert_close(
            policy.loss(vals, s, costs),
            policy.loss(vals.flip(1), s.flip(1), costs[:, [1, 0, 2]]),
        )
