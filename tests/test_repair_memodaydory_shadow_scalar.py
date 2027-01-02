"""Tiny artificial scalar reads against a materialized reference."""

import unittest

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_shadow_scalar import projected


def _read(x, theta):
    return F.normalize(x, dim=1, eps=1e-12) @ theta[:-1] + theta[-1]


class ShadowScalarTest(unittest.TestCase):
    def test_signed_nonunit_and_mixed_exact(self):
        for dtype in (torch.float32, torch.float64):
            rng = torch.Generator().manual_seed(47)

            def sample(*shape, rng=rng, dtype=dtype):
                return torch.randn(*shape, generator=rng, dtype=dtype)

            h = sample(9, 17).T.contiguous().T
            h[3] = 0
            vector = sample(17) * 3
            amplitude = (
                h.norm(dim=1)
                * torch.linspace(-0.05, 0.05, 9, dtype=dtype)
                / vector.norm()
            )
            amplitude[::2] = 0
            theta = sample(18)
            args = h, amplitude, vector, theta
            before = [arg.clone() for arg in args]
            actual = projected(*args)
            expected = _read(h + amplitude[:, None] * vector, theta)
            tol = 2e-6 if dtype == torch.float32 else 2e-14
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
            unchanged = amplitude == 0
            plain = _read(h, theta)
            self.assertEqual(
                actual[unchanged].numpy().tobytes(), plain[unchanged].numpy().tobytes()
            )
            for old, new in zip(before, args, strict=True):
                self.assertTrue(torch.equal(old, new))

    def test_zero_amplitude_and_zero_direction(self):
        for dtype in (torch.float32, torch.float64):
            h = torch.tensor([[1.0, -2.0], [0.0, 0.0], [1e-14, -3e-14]], dtype=dtype)
            theta = torch.tensor([2.0, 3.0, 0.1], dtype=dtype)
            baseline = _read(h, theta)
            for a, v in (
                (torch.zeros(3, dtype=dtype), theta[:2]),
                (torch.ones(3, dtype=dtype), torch.zeros(2, dtype=dtype)),
            ):
                result = projected(h, a, v, theta)
                self.assertEqual(result.numpy().tobytes(), baseline.numpy().tobytes())

    def test_epsilon_boundary_and_opposed_direction(self):
        for dtype in (torch.float32, torch.float64):
            h = torch.tensor(
                [[1e-14, 0], [1e-12, 0], [1.01e-12, 0], [1.0, 0]], dtype=dtype
            )
            vector = torch.tensor([-2.0, 0], dtype=dtype)
            a = h[:, 0] * 0.025
            theta = torch.tensor([1.0, 0.0, -0.5], dtype=dtype)
            result = projected(h, a, vector, theta)
            expected = torch.tensor([0.0095, 0.95, 0.9595, 1], dtype=dtype) - 0.5
            tol = 1e-7 if dtype == torch.float32 else 1e-14
            torch.testing.assert_close(result, expected, rtol=tol, atol=tol)

    def test_extreme_scales_stay_finite(self):
        for dtype, power in ((torch.float32, 30), (torch.float64, 200)):
            large = float(10**power)
            h = torch.tensor([[large, 0.0], [1.0, 0.0]], dtype=dtype)
            vector = torch.tensor([0.0, large], dtype=dtype)
            theta = torch.tensor([1.0, 2.0, 0.0], dtype=dtype)
            amplitude = torch.tensor([-0.05, 0.05 / large], dtype=dtype)
            expected = torch.tensor([0.9, 1.1], dtype=dtype) / 1.0025**0.5
            actual = projected(h, amplitude, vector, theta)
            torch.testing.assert_close(actual, expected)

    def test_relative_limit(self):
        for dtype in (torch.float32, torch.float64):
            h = torch.tensor([[1.0, 0.0]], dtype=dtype)
            theta = torch.tensor([2.0, 3.0, 0.1], dtype=dtype)
            vector = torch.tensor([2.0, 0], dtype=dtype)
            a = torch.tensor([0.05001 / 2], dtype=dtype)
            projected(h, a, vector, theta)
            for too_large in (1.001 * a, -1.001 * a):
                with self.assertRaises(ValueError):
                    projected(h, too_large, vector, theta)
            with self.assertRaises(ValueError):
                projected(torch.zeros_like(h), a, vector, theta)

    def test_invalid_inputs(self):
        args = (torch.eye(2), torch.zeros(2), torch.ones(2), torch.ones(3))
        for i, src in enumerate(args):
            for invalid in (
                None,
                src[:1],
                src.double(),
                src.clone().fill_(float("nan")),
                src.clone().fill_(float("inf")),
            ):
                values = list(args)
                values[i] = invalid
                with self.assertRaises(ValueError):
                    projected(*values)
        with self.assertRaises(ValueError):
            projected(*(arg.half() for arg in args))


if __name__ == "__main__":
    unittest.main()
