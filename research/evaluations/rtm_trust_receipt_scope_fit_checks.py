"""R1490. A/B symmetry, zero-read equivalence, gradients, independence from future targets."""

import unittest

import numpy as np
import rtm_trust_receipt_scope_fit as f
import torch


class ScoringTests(unittest.TestCase):
    def test_symmetry(self):
        a = torch.tensor([[0.0001, 0.00003], [0.01, 0.01]], dtype=torch.double)
        b = torch.tensor(
            [[0.09, -0.02], [0.1, 0.2]], dtype=torch.double, requires_grad=True
        )
        c = torch.tensor([[0.2, 0.4], [0.17, 0.1]], dtype=torch.double)
        self.assertTrue(torch.autograd.gradcheck(lambda z: f.loss(a, z, c), (b,)))
        torch.testing.assert_close(
            f.loss(a, b, c), f.loss(a.flip(1), b.flip(1), c.flip(1))
        )
        self.assertTrue(torch.equal(a.argmax(1), f.score(a, b * 0).argmax(1)))

    def test_decisions(self):
        part = {
            "x": np.zeros((256, 2, 8)).tolist(),
            "scores": {"scope_off": np.ones((256, 2)).tolist()},
        }
        signals = {k: [[0.0, 0.0]] * 256 for k in f.READ | f.ABLATE}
        self.assertTrue(
            all(not np.asarray(v).any() for v in f.decisions(part, signals).values())
        )
        signals[f.PRIMARY] = [[0.0, 0.1]] * 256
        pred = f.decisions(part, signals)
        self.assertTrue((np.array(pred[f.PRIMARY]) == [0, 1]).all())
        self.assertFalse(np.array(pred["scope_off"]).any())
