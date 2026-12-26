"""Toy suffix checks using only local synthetic tensors and seeded readers."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tangent_suffix as suffix
    from rtm_repair_memodaydory_model import Dory, recurrent
    from test_repair_memodaydory_suffix_model import readers


def sample(n):
    rng = torch.Generator(device="cpu").manual_seed(613)
    return torch.randn(n, 8, dtype=torch.float64, generator=rng)


@unittest.skipIf(torch is None, "requires torch")
class TangentSuffix(unittest.TestCase):
    def test_raw_taps_against_full_conditioned_network(self):
        captures = {}

        class Capture(Dory):
            def layer(self, x, j, cond=None):
                y = super().layer(x, j, cond)
                if j in (42, 46, 51):
                    captures[j] = y[:, 0, :].clone()
                return y

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            template, _, _ = readers(torch.float64, end=6)
            full = Capture(template.c, template.w, backend=recurrent)
            full.finish(sample(5)[:, None, :], 1)
        expected = torch.stack((captures[46], captures[51]), dim=1)
        for serial in (False, True):
            result = suffix.forward(captures[42], serial=serial)
            torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)

    def test_replay_shapes_and_batch_independence(self):
        for n in (1, 3, 19):
            x = sample(2 * n)[::2]
            before = x.clone()
            got = suffix.forward(x)
            self.assertEqual(got.shape, (n, 2, 8))
            self.assertEqual(got.dtype, torch.float64)
            self.assertEqual(got.device.type, "cpu")
            self.assertTrue(torch.equal(x, before))
            replay = suffix.forward(x, serial=True)
            torch.testing.assert_close(got, replay, atol=1e-12, rtol=1e-12)
            selected = [n - 1, 0, n - 1]
            torch.testing.assert_close(
                suffix.forward(x[selected]), got[selected], atol=1e-12, rtol=1e-12
            )

    def test_derivatives_match_recurrent_finite_differences(self):
        x = sample(3).requires_grad_()
        v = sample(6)[3:]
        tape = suffix.forward(x)
        eps = 1e-6
        plus = suffix.forward(x + eps * v, serial=True)
        minus = suffix.forward(x - eps * v, serial=True)
        self.assertFalse(plus.requires_grad)
        for stage in (0, 1):
            loss = tape[:, stage].square().mean()
            (gradient,) = torch.autograd.grad(loss, x, create_graph=True)
            self.assertTrue(torch.isfinite(gradient).all() and gradient.norm() > 0)
            derivative = (gradient * v).sum()
            estimate = (
                plus[:, stage].square().mean() - minus[:, stage].square().mean()
            ) / (2 * eps)
            torch.testing.assert_close(derivative, estimate, rtol=1e-6, atol=1e-8)
            (second,) = torch.autograd.grad(derivative, x, retain_graph=True)
            self.assertTrue(torch.isfinite(second).all())

    def test_cache_survives_cold_inference_without_mutating_rng(self):
        suffix._fixture.cache_clear()
        self.addCleanup(suffix._fixture.cache_clear)
        before = torch.random.get_rng_state()
        x = sample(4)
        with patch.object(suffix, "readers", wraps=readers) as create:
            with torch.inference_mode():
                first = suffix.forward(x)
                suffix.forward(x, serial=True)
                baseline = first.clone()
                first.zero_()
            for _ in range(2):
                row = x.clone().requires_grad_()
                output = suffix.forward(row)
                self.assertTrue(torch.equal(output, baseline))
                output.sum().backward()
                self.assertTrue(torch.isfinite(row.grad).all())
                suffix.forward(row, serial=True)
            self.assertEqual(create.call_count, 2)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_invalid_inputs(self):
        h = sample(5)
        for bad in (
            h.float(),
            h[:, :-1],
            h[0],
            h[:0],
            h[:, None],
            h.to_sparse(),
            h.to("meta"),
            h * torch.nan,
            h * torch.inf,
            [h],
        ):
            with self.assertRaises(ValueError):
                suffix.forward(bad)
        with self.assertRaises(ValueError):
            suffix.forward(h, serial=1)
