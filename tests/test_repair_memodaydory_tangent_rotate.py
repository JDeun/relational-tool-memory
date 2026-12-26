"""Synthetic checks of fixed-head rotations, QR replay and vector gradients."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_tangent_rotate import reference, rotate


def toy(dtype):
    generator = torch.Generator().manual_seed(804)
    h = torch.randn(7, 19, generator=generator, dtype=dtype)
    theta = torch.randn(20, generator=generator, dtype=dtype)
    v = torch.randn(19, generator=generator, dtype=dtype)
    scale = h.new_tensor([-1, -0.5, -0.125, 0, 0.125, 0.5, 1])
    return h, theta, v, scale


@unittest.skipIf(torch is None, "requires torch")
class TangentRotation(unittest.TestCase):
    def test_known_signed_angles(self):
        h = torch.tensor([[2, 3, 0], [2, -3, 0], [2, 3, 0]], dtype=torch.float64)
        theta = h.new_tensor([4, 0, 0, 7])
        v = h.new_tensor([-2, 1, 5])
        scale = h.new_tensor([1, -1, 0])
        angle = scale * 0.05
        expected = torch.stack((h[:, 0], h[:, 1] * angle.cos(), 3 * angle.sin()), dim=1)
        torch.testing.assert_close(
            rotate(h, theta, v, scale), expected, rtol=1e-14, atol=1e-14
        )
        replay = reference(*(x.numpy() for x in (h, theta, v, scale)))
        np.testing.assert_allclose(replay, expected.numpy(), rtol=1e-14, atol=1e-14)

    def test_preserves_length_and_normalized_readout(self):
        for dtype, tol in ((torch.float32, 2e-6), (torch.float64, 2e-13)):
            h, theta, v, scale = args = toy(dtype)
            before = tuple(x.clone() for x in args)
            out = rotate(*args)
            self.assertEqual(out.dtype, dtype)
            self.assertFalse(torch.equal(out, h))
            self.assertTrue(torch.equal(out[scale == 0], h[scale == 0]))
            torch.testing.assert_close(
                out.norm(dim=1), h.norm(dim=1), rtol=tol, atol=tol
            )
            expected = torch.nn.functional.normalize(h, dim=1) @ theta[:-1] + theta[-1]
            actual = torch.nn.functional.normalize(out, dim=1) @ theta[:-1] + theta[-1]
            torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
            qr = reference(*(x.double().numpy() for x in args))
            np.testing.assert_allclose(out.numpy(), qr, rtol=tol, atol=tol)
            # Adding a head-parallel direction does not change the tangent.
            new = rotate(h, theta, 2 * v + theta[:-1], scale)
            torch.testing.assert_close(new, out, rtol=tol, atol=tol)
            torch.testing.assert_close(
                rotate(h, theta, -v, -scale), out, rtol=tol, atol=tol
            )
            for a, b in zip(args, before, strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_zero_and_degenerate_rows_are_bitwise_unchanged(self):
        h = torch.tensor(
            [[0, 0, -0.0], [1, 0, 0], [2, 3, 0], [2, 0, 3], [2, -0.0, 3]],
            dtype=torch.float64,
        )
        theta = h.new_tensor([1, 0, 0, 4])
        v = h.new_tensor([5, 7, 0])
        scale = h.new_tensor([1, 1, 1, 1, 0])
        keep = [0, 1, 2, 4]
        result = rotate(h, theta, v, scale)
        self.assertTrue(
            torch.equal(result[keep].view(torch.int64), h[keep].view(torch.int64))
        )
        self.assertFalse(torch.equal(result[3], h[3]))
        qr = reference(*(x.numpy() for x in (h, theta, v, scale)))
        np.testing.assert_array_equal(
            qr[keep].view(np.uint64), h.numpy()[keep].view(np.uint64)
        )
        for inputs in (
            (h, theta * 0, v, scale),
            (h, theta, v * 0, scale),
            (h, theta, theta[:-1], scale),
            (h[:, :2], theta[:3], v[:2], scale),
        ):
            self.assertTrue(torch.equal(rotate(*inputs), inputs[0]))
            np.testing.assert_array_equal(
                reference(*(x.numpy() for x in inputs)), inputs[0].numpy()
            )

    def test_large_and_small_dynamic_ranges(self):
        h, theta, v, scale = toy(torch.float64)
        factors = h.new_tensor([1e-220, 1e-150, 1e-70, 1, 1e70, 1e150, 1e220])[:, None]
        expected = rotate(h, theta, v, scale)
        args = h * factors, theta * 1e-220, v * 1e220, scale
        out = rotate(*args)
        torch.testing.assert_close(out / factors, expected, rtol=2e-13, atol=2e-13)
        qr = reference(*(x.numpy() for x in args))
        np.testing.assert_allclose(
            qr / factors.numpy(), expected.numpy(), rtol=2e-13, atol=2e-13
        )

    def test_vector_gradient_matches_finite_differences(self):
        h, theta, v, scale = toy(torch.float64)
        v.requires_grad_()
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda direction: rotate(h, theta, direction, scale),
                (v,),
                fast_mode=True,
            )
        )
        cost = (rotate(h, theta, v, scale) * h.roll(1, dims=1)).sum()
        (gradient,) = torch.autograd.grad(cost, v)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()), 1e-6)
        self.assertAlmostEqual(float(gradient @ theta[:-1]), 0.0, places=12)
        self.assertAlmostEqual(float(gradient @ v.detach()), 0.0, places=12)

    def test_malformed_arguments(self):
        h, theta, v, scale = args = toy(torch.float64)
        for i, bad in (
            (0, h[:0]),
            (0, h[:, :0]),
            (0, h[:, None]),
            (0, h.float()),
            (1, theta[:-1]),
            (1, theta * torch.nan),
            (2, v[None]),
            (2, v * torch.inf),
            (3, scale + 0.001),
            (3, scale - 0.001),
            (3, scale[:, None]),
        ):
            inputs = list(args)
            inputs[i] = bad
            with self.assertRaises(ValueError):
                rotate(*inputs)
            with self.assertRaises(ValueError):
                reference(*(x.numpy() for x in inputs))
        with self.assertRaises(ValueError):
            rotate(h, theta, v.to("meta"), scale)
