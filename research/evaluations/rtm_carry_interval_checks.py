"""R1103. Differentiate the exact interval posterior and enforce online order."""

import unittest

import numpy as np
import rtm_carry_intervals as study
import rtm_carry_state_checks as dense
import torch


class IntervalChecks(unittest.TestCase):
    def test_windows(self):
        first, prior, rows, ledger, data, signals = dense.inputs(7, 32)
        for start in (0, 1, 12, 16):
            t = study.build(data, start, 16)
            s = signals[:, start : start + 16].copy()
            p = study.fit.intervals(
                torch.from_numpy(s), torch.from_numpy(np.stack([t, t]))
            )
            for j, x in enumerate(s):
                all_s = np.zeros_like(signals[0])
                all_s[start : start + 16] = x
                _, ref = dense.dense(first, prior, rows, ledger, all_s)
                expected = ref[start : start + 16, :, 1].sum(-1)
                np.testing.assert_allclose(p[j].numpy(), expected, rtol=0, atol=1e-12)

    def test_gradient(self):
        *_, data, signals = dense.inputs(5, 16)
        table = torch.from_numpy(study.build(data, 4, 6))[None]
        s = torch.tensor(signals[:1, 4:10], requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                study.fit.intervals, (s, table), atol=1e-8, rtol=1e-5
            )
        )
        p = study.fit.intervals(s, table)
        g = torch.autograd.grad(p[0, 3], s)[0]
        self.assertFalse(g[:, 4:].any())
        self.assertGreater(g[:, :3].abs().max().item(), 1e-7)
        torch.testing.assert_close(
            g.sum(-1), torch.zeros_like(g[..., 0]), rtol=0, atol=1e-12
        )
        future = s.detach().clone()
        future[:, 4:, 1] += 1e5
        torch.testing.assert_close(
            study.fit.intervals(future, table)[:, :4], p[:, :4], rtol=0, atol=0
        )

    def test_instant_derivative_only(self):
        *_, data, signals = dense.inputs(5, 20)
        table = torch.from_numpy(
            np.stack([study.build(data, start, 8) for start in (0, 8)])
        )
        s = torch.from_numpy(signals[:, :8])

        def compare(x, stop=False):
            return study.fit.intervals(x, table, stop_past=stop)

        self.assertTrue(torch.equal(compare(s), compare(s, True)))
        jac = torch.autograd.functional.jacobian
        full = jac(compare, s)
        short = jac(lambda v: compare(v, True), s)
        mask = torch.eye(8, dtype=torch.bool)[None, :, None, :, None]
        self.assertGreater(full.masked_select(~mask).abs().max().item(), 1e-7)
        self.assertFalse(short.masked_select(~mask).any())
        torch.testing.assert_close(short, full * mask, rtol=0, atol=1e-13)

    def test_equal_and_training(self):
        table, idx = study.fit.load(study.PATH, "cpu")
        self.assertEqual(len(idx.unique()), 2048)
        x = torch.zeros(128, 16, 3)
        p = study.fit.intervals(x, table)
        data = study.b.fresh.read(study.state.aligned.controls.bundle)
        expected = (
            np.array([r["x"] for r in data["sets"][:4]])
            .reshape(-1, 3, 2)[idx.numpy(), :, 1]
            .sum(-1)
        )
        np.testing.assert_allclose(p.numpy(), expected, rtol=0, atol=1e-10)
