"""Synthetic CPU checks of a single rank-one write to each GDP value head."""

import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_delta import correction
    from rtm_repair_memodaydory_deltacheck import full
    from rtm_repair_memodaydory_model import parallel, recurrent


def synthetic(dtype):
    # Three distinct write ordinals, two key heads and three value heads per key.
    b, t, m, h, n, d, f = 3, 5, 3, 2, 6, 4, 3

    def wave(*shape):
        return torch.sin(
            torch.arange(1, math.prod(shape) + 1, dtype=dtype, device="cpu") * 0.73
        ).reshape(shape)

    return (
        wave(b, t, h, d),
        wave(b, t, m, h, d),
        wave(b, t, m, n, f),
        -0.4 + 0.3 * wave(b, t, n),
        0.5 + 0.4 * wave(b, t, m, n),
        torch.tensor([0, 2, t - 1], dtype=torch.long),
        wave(b, n, d),
        wave(b, n, f),
    )


@unittest.skipIf(torch is None, "requires torch")
class RankOneGDP(unittest.TestCase):
    def test_full_recurrence_and_parallel_grouped_heads(self):
        for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 2e-5)):
            q, k, v, g, beta, when, u, w = synthetic(dtype)
            expected = full(q, k, v, g, beta, when, u, w)
            delta = correction(q, k, g, beta, when, u, w)
            self.assertEqual(delta.shape, (3, 5, 6, 3))
            self.assertEqual(delta.dtype, dtype)
            for implementation in (recurrent, parallel):
                baseline = implementation(q, k, v, g, beta)
                torch.testing.assert_close(
                    baseline + delta, expected, rtol=tol, atol=tol
                )
            for i, at in enumerate(when.tolist()):
                self.assertEqual(torch.count_nonzero(delta[i, :at]).item(), 0)
                self.assertTrue((delta[i, at].norm(dim=-1) > 0).all())
                # The first read sees the entire update before any decay.
                for j in range(6):
                    query = q[i, at, j // 3]
                    coeff = query @ u[i, j] / torch.sqrt(query @ query + 1e-6)
                    want = w[i, j] * coeff / math.sqrt(4)
                    torch.testing.assert_close(
                        delta[i, at, j], want, rtol=tol, atol=tol
                    )

    def test_no_access_to_updates_through_write_token(self):
        q, k, _, g, beta, when, u, w = synthetic(torch.float64)
        reference = correction(q, k, g, beta, when, u, w)
        for i, t in enumerate(when.tolist()):
            k[i, : t + 1] = 0
            g[i, : t + 1] = -500
            beta[i, : t + 1] = 0
        torch.testing.assert_close(
            correction(q, k, g, beta, when, u, w), reference, rtol=0, atol=0
        )

    def test_decay_then_erase_then_reset(self):
        q = torch.ones(1, 5, 1, 1, dtype=torch.float64)
        k = q.unsqueeze(2)
        g = torch.full((1, 5, 1), math.log(0.5), dtype=q.dtype)
        g[:, 4] = -1000
        beta = torch.ones(1, 5, 1, 1, dtype=q.dtype)
        beta[:, 2] = 0
        when = torch.tensor([1])
        u = torch.full((1, 1, 1), 2.0, dtype=q.dtype)
        w = torch.full((1, 1, 1), -3.0, dtype=q.dtype)
        delta = correction(q, k, g, beta, when, u, w)
        # Key normalization has epsilon, so beta=1 leaves a tiny residual.
        first = -6 / math.sqrt(1 + 1e-6)
        expected = torch.tensor(
            [0.0, first, first / 2, first / 4 * (1 - 1 / (1 + 1e-6)), 0.0],
            dtype=q.dtype,
        )
        torch.testing.assert_close(delta.flatten(), expected, rtol=1e-10, atol=1e-14)

    def test_zero_factors(self):
        q, k, v, g, beta, when, u, w = synthetic(torch.float64)
        plain = recurrent(q, k, v, g, beta)
        for a, b in ((u, w * 0), (u * 0, w)):
            delta = correction(q, k, g, beta, when, a, b)
            self.assertEqual(torch.count_nonzero(delta).item(), 0)
            torch.testing.assert_close(
                full(q, k, v, g, beta, when, a, b), plain, rtol=1e-11, atol=1e-11
            )

    def test_gradients_through_all_inputs(self):
        q, k, v, g, beta, when, u, w = synthetic(torch.float64)
        inputs = (q, k, v, g, beta, u, w)
        for tensor in inputs:
            tensor.requires_grad_()
        baseline = full(q, k, v, g, beta, when, u, w)

        def gradients(y):
            probe = torch.linspace(-1, 1, y.numel(), dtype=y.dtype).reshape_as(y)
            return torch.autograd.grad((y * probe).sum(), inputs)

        expected = gradients(baseline)
        for implementation in (recurrent, parallel):
            value = implementation(q, k, v, g, beta) + correction(
                q, k, g, beta, when, u, w
            )
            actual = gradients(value)
            for test, want in zip(actual, expected, strict=True):
                self.assertTrue(torch.isfinite(test).all())
                torch.testing.assert_close(test, want, rtol=1e-9, atol=1e-11)

    def test_invalid_ordinals_and_dimensions(self):
        q, k, _, g, beta, when, u, w = synthetic(torch.float64)
        args = [q, k, g, beta, when, u, w]
        for i, bad in (
            (4, torch.tensor([-1, 1, 3])),
            (4, torch.tensor([0, 1, 5])),
            (4, when.double()),
            (4, when[:, None]),
            (4, when[:-1]),
            (0, q[:, :-1]),
            (1, k[:, :, :-1]),
            (1, k[..., :-1]),
            (2, g[:, :, :-1]),
            (2, -g),
            (3, beta[:, :-1]),
            (3, -beta),
            (3, 1 + beta),
            (5, u[:, :-1]),
            (5, u.float()),
            (6, w[:-1]),
            (6, torch.full_like(w, torch.nan)),
        ):
            invalid = args.copy()
            invalid[i] = bad
            with self.subTest(index=i, shape=bad.shape), self.assertRaises(ValueError):
                correction(*invalid)
        with self.assertRaises(ValueError):
            correction(q, k, g[:, :, :5], beta[:, :, :, :5], when, u[:, :5], w[:, :5])
