"""Verify the four-state update, two-token routing and adoption gates."""

import unittest

import numpy as np
import rtm_trust_cause_attention_score as study
import torch

net = study.fit.net


class CauseChecks(unittest.TestCase):
    def test_no_change_and_intervention(self):
        p = torch.tensor(
            [[0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.05, 0.05]], dtype=torch.float64
        )
        x = torch.cat([p, p], 1) / 2
        w = torch.eye(8, dtype=torch.float64).repeat(2, 1, 1)
        z = net.write(x, w)
        torch.testing.assert_close(z[:, :, 0], p)
        torch.testing.assert_close(z[:, :, 1], torch.zeros_like(p))
        torch.testing.assert_close(net.revise(x, net.direct(z)), p.reshape(1, 4, 2))
        current = x.clone()
        current[:, 8:] = x[:, 8:].flip(1)
        m = net.write(current, w)
        torch.testing.assert_close(m[:, :, 0], z[:, :, 0])
        self.assertGreater(float(m[:, :, 1].norm()), 0.0)
        out = net.revise(current, net.direct(m))
        base = current[:, 8:].reshape(1, 4, 2)
        torch.testing.assert_close(
            out[:, :, 1] / out[:, :, 0], base[:, :, 1] / base[:, :, 0]
        )
        torch.testing.assert_close(out.sum(), torch.tensor(1.0, dtype=out.dtype))

    def test_normalized_softmax(self):
        g = torch.Generator().manual_seed(166802)
        a = torch.randn((8, 24), generator=g, dtype=torch.float64)
        v = torch.randn((8, 24, 3), generator=g, dtype=torch.float64)
        z = torch.randn((5, 8, 2), generator=g, dtype=torch.float64)
        ids = net.attention.POSITIONS
        perturbed = a.expand(5, -1, -1).clone()
        perturbed[:, :, ids] += 4 * z.tanh()
        base = (a.softmax(-1)[:, :, None] * v).sum(1)
        full = (perturbed.softmax(-1)[:, :, :, None] * v).sum(2)
        coefficients = net.attention.coefficients(z, a.softmax(-1)[:, ids])
        delta = ((v[:, ids] - base[:, None]) * coefficients[:, :, :, None]).sum(2)
        torch.testing.assert_close(base + delta, full, rtol=0, atol=1e-12)

    def test_tie_and_retraction(self):
        y = np.zeros((4, 32, 64))
        p = np.ones_like(y) * 0.4
        controls = {k: p for k in ["age_both"] + list(map(str, range(79)))}
        pred = {k: p for k in study.fit.ARMS}
        item = {"matched": [True, False] * 16, "data": {"novel": [True] * 32}}
        phase = y.copy()
        phase[:, :16, :4] = np.arange(1, 5)
        args = ([item] * 4, y, phase, controls, np.ones((2, 64)))
        out = study.evaluate(*args, pred)
        self.assertEqual(len(out["vs"]), 87)
        self.assertFalse(out["pass"])
        self.assertTrue(study.evaluate(*args, pred | {"internal": y})["pass"])
        with self.assertRaises(AssertionError):
            study.evaluate(*args, pred | {"no_relation": y})
