"""Small grouped GDP checks against both Dory reference paths."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_head_gdp import grouped
    from rtm_repair_memodaydory_model import parallel, recurrent


def example(dtype, h=3, repeats=12, m=3, t=7):
    rng = torch.Generator(device="cpu").manual_seed(321)
    b, n, d, f = 3, h * repeats, 4, 5

    def sample(*shape):
        return torch.randn(*shape, dtype=dtype, generator=rng)

    return (
        sample(b, t, h, d),
        sample(b, t, m, h, d),
        sample(b, t, m, n, f),
        -sample(b, t, n).abs(),
        sample(b, t, m, n).sigmoid(),
    )


@unittest.skipIf(torch is None, "requires torch")
class GroupedGDP(unittest.TestCase):
    def test_mixed_layouts_and_head_counts(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            for geometry in ((3, 12, 3, 7), (5, 2, 1, 5), (1, 5, 3, 1), (1, 1, 2, 3)):
                args = example(dtype, *geometry)
                refs = parallel(*args), recurrent(*args)
                # Non-contiguous on the projection axis, including decay and beta.
                strided = tuple(torch.stack((a, -a), dim=-1)[..., 0] for a in args)
                for block in (1, 2, 32):
                    with self.subTest(dtype=dtype, geometry=geometry, block=block):
                        for x in (args, strided):
                            got = grouped(*x, block=block)
                            for ref in refs:
                                torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
                            last = torch.tensor(
                                [0, geometry[-1] // 2, geometry[-1] - 1]
                            )
                            single = grouped(*x, last=last, block=block)
                            for ref in refs:
                                torch.testing.assert_close(
                                    single,
                                    ref[torch.arange(3), last],
                                    rtol=tol,
                                    atol=tol,
                                )

    def test_last_ignores_unused_queries_and_padding(self):
        args = example(torch.float64)
        last = torch.tensor([0, 99, 4, 99, 2, 99])[::2]
        expected = recurrent(*args)[torch.arange(3), last]
        for i, end in enumerate(last.tolist()):
            # Unused queries include even the earlier tokens.
            args[0][i, :end] = torch.nan
            for x in args:
                x[i, end + 1 :] = torch.nan
        before = [x.clone() for x in args]
        result = grouped(*args, last=last)
        torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
        for a, b in zip(args, before, strict=True):
            torch.testing.assert_close(a, b, equal_nan=True, atol=0, rtol=0)
        self.assertEqual(last.tolist(), [0, 4, 2])

    def test_gradients_and_unchanged_inputs(self):
        args = example(torch.float64, h=3, repeats=2, m=3, t=4)
        original = [x.clone() for x in args]
        for x in args:
            x.requires_grad_()
        for last in (None, torch.tensor([3, 0, 2])):
            expected = parallel(*args)
            if last is not None:
                expected = expected[torch.arange(3), last]
            got = grouped(*args, last=last)
            with torch.no_grad():
                scratch = grouped(*args, last=last)
            torch.testing.assert_close(got, scratch, rtol=1e-12, atol=1e-12)
            actual_grad = torch.autograd.grad(got.square().sum(), args)
            reference_grad = torch.autograd.grad(expected.square().sum(), args)
            for actual, target in zip(actual_grad, reference_grad, strict=True):
                torch.testing.assert_close(actual, target, atol=1e-12, rtol=1e-12)
        for value, saved in zip(args, original, strict=True):
            self.assertTrue(torch.equal(value, saved))

    def test_rejections(self):
        args = example(torch.float32)
        q, k, v, log_g, beta = args
        for index, value in (
            (0, q.to("meta")),
            (0, q.to_sparse()),
            (0, q[..., 0]),
            (0, q[:, :0]),
            (0, q.numpy()),
            (1, k.double()),
            (1, k[:, :, :1]),
            (2, v[:, :, :, :-1]),
            (2, v[:, :-1]),
            (3, log_g[:, :, :-1]),
            (4, beta[..., :2]),
        ):
            altered = list(args)
            altered[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                grouped(*altered)
        for block in (0, -1, False, 1.5):
            with self.assertRaises(ValueError):
                grouped(*args, block=block)
        last = torch.tensor([0, 2, 6])
        for bad in (
            last - 1,
            last + 1,
            last[:2],
            last[:, None],
            last.tolist(),
            last.to("meta"),
            last.to_sparse(),
            last.int(),
        ):
            with self.assertRaises(ValueError):
                grouped(*args, last=bad)
        with self.assertRaises(ArithmeticError):
            grouped(q * torch.nan, k, v, log_g, beta)
