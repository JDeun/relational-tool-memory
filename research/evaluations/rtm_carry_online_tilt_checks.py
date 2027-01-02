"""R2088. Verify timestamp censoring, correction replay and posterior arithmetic."""

import unittest

import numpy as np
import rtm_carry_online_timeline as inputs
import torch
from rtm_carry_online_tilt import project


class RecoveryTimeline(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2088)
        steps = np.arange(2, 64, 8)
        self.args = (
            rng.dirichlet(np.ones(3)),
            rng.dirichlet(np.ones(3)),
            [
                (*torch.from_numpy(rng.random((2, 3, 16)) / 20), 1 + t % 3, 0)
                for t in range(64)
            ],
            steps,
            rng.uniform(0.001, 0.08, (63, 2)),
        )
        self.read = rng.integers(2, size=8)
        self.slots = rng.integers(3, size=8)

    def test_replay(self):
        before = inputs.trace(self.args, self.slots, self.read)
        changed = self.read.copy()
        changed[4:] ^= 1
        altered = inputs.trace(self.args, self.slots, changed)
        verified = inputs.trace(
            self.args, self.slots, self.read, (4, int(self.read[4]))
        )
        boundary = self.args[3][4]
        for results in (altered, verified):
            np.testing.assert_array_equal(before[0][:4], results[0][:4])
            for left, right in zip(before[1:], results[1:], strict=True):
                np.testing.assert_array_equal(left[:boundary], right[:boundary])
            self.assertGreater(np.max(abs(results[-1] - before[-1])), 1e-6)
        after = inputs.trace(self.args, self.slots, self.read)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_explicit(self):
        _, mass, hit, p = inputs.trace(self.args, self.slots, self.read)
        steps = self.args[3]
        s = np.linspace(-2.7, 3.3, 8)
        arguments = [torch.from_numpy(x) for x in (mass, hit, p, steps)]
        np.testing.assert_array_equal(project(torch.zeros(8), *arguments), p)
        for latest in (False, True):
            pred = project(torch.tensor(s), *arguments, latest=latest)
            expected = []
            for t in range(64):
                k = int(np.count_nonzero(steps <= t))
                extra = np.ones(9)
                for j in range(k):
                    extra[j] = np.exp(np.tanh(s[k - 1] if latest else sum(s[j:k])))
                yes = np.r_[hit[t], p[t] - hit[t].sum()]
                den = np.r_[mass[t], 1 - mass[t].sum()]
                expected.append(float((extra @ yes) / (extra @ den)))
            np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-12)
            altered = torch.tensor(s)
            altered[4:] += 10
            other = project(altered, *arguments, latest=latest)
            np.testing.assert_array_equal(pred[: steps[4]], other[: steps[4]])

    def test_batch_and_gradient(self):
        _, m, h, p = inputs.trace(self.args, self.slots, self.read)
        args = [torch.from_numpy(x).expand(2, 9, *x.shape) for x in (m, h, p)]
        t = torch.from_numpy(self.args[3]).expand(2, 8)
        score = (
            torch.linspace(-0.4, 0.7, 144, dtype=torch.float64)
            .reshape(2, 9, 8)
            .requires_grad_()
        )
        result = project(score, *args, t)
        np.testing.assert_allclose(
            result[1].detach(),
            project(score[1], *(x[1] for x in args), t[1]).detach(),
            atol=1e-12,
            rtol=0,
        )
        result[:, :, : t[0, 4]].sum().backward()
        self.assertGreater(float(score.grad.abs().sum()), 0)
        self.assertEqual(float(score.grad[:, :, 4:].abs().max()), 0)
