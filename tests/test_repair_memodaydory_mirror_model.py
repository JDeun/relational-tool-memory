"""Small synthetic geometric checks of paired write reflection."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_mirror_model import reflect


@unittest.skipIf(torch is None, "requires torch")
class Mirror(unittest.TestCase):
    def test_mixed_ranks_dependencies_and_opposite_steps(self):
        for dtype in (torch.float32, torch.float64):
            e = torch.eye(5, dtype=dtype)
            state = torch.stack((0 * e[0], -3 * e[0], e[1], 2 * e[1], e[1], e[2]))
            step = torch.tensor(
                [[1, -2, 3, 4, -5], [-1, 2, -3, -4, 5]], dtype=dtype
            ).repeat(3, 1)
            probe = 7 * e[0]
            before = tuple(x.clone() for x in (state, step, probe))
            step.requires_grad_()
            out, rank = reflect(state, step, probe)
            self.assertFalse(out.requires_grad)
            self.assertEqual(rank.dtype, torch.int64)
            self.assertEqual(rank.tolist(), [1, 2, 3])
            self.assertTrue(torch.equal(out[::2], -out[1::2]))
            signs = torch.arange(5)[None, :] < rank.repeat_interleave(2)[:, None]
            torch.testing.assert_close(
                out, torch.where(signs, step, -step), rtol=0, atol=0
            )
            torch.testing.assert_close((state, step, probe), before, rtol=0, atol=0)
            zeros = torch.zeros_like(step)
            self.assertTrue(torch.equal(reflect(state, zeros, probe)[0], zeros))

    def test_nonaxis_involution_and_swaps(self):
        for dtype in (torch.float32, torch.float64):
            probe = torch.tensor([1, 1, 0, 0], dtype=dtype)
            state = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 1]], dtype=dtype)
            step = torch.tensor([[4, -3, 2, -1], [1, 0, -0.25, 0.75]], dtype=dtype)
            # In four dimensions the complement is the line through this normal.
            normal = torch.tensor([1, -1, 1, -1], dtype=dtype) / 2
            expected = step - 2 * (step @ normal)[:, None] * normal
            out, rank = reflect(state, step, probe)
            self.assertEqual(rank.tolist(), [3])
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(out.norm(dim=1), step.norm(dim=1))
            axes = torch.cat((probe[None], state))
            torch.testing.assert_close(out @ axes.T, step @ axes.T)
            torch.testing.assert_close(reflect(state, out, probe)[0], step)
            swapped, r = reflect(state.flip(0), step.flip(0), probe)
            torch.testing.assert_close(swapped, out.flip(0))
            self.assertEqual(r.tolist(), [3])

    def test_relative_threshold_and_order(self):
        e = torch.eye(4, dtype=torch.float64)
        probe = e[0] * 1e-300
        # Individually normalize before applying the absolute residual test.
        state = torch.stack(
            (
                e[0] + 1e-12 * e[1],
                0 * e[1],
                1e200 * (e[0] + 2e-12 * e[1]),
                e[1] * 1e-200,
                e[0] + 9e-13 * e[1],
                e[0] + 9e-13 * e[2],
                e[1],
                e[1] + 2e-12 * e[2],
            )
        )
        step = e[2].expand_as(state)
        out, rank = reflect(state, step, probe)
        self.assertEqual(rank.tolist(), [1, 2, 1, 3])
        torch.testing.assert_close(out[:-2], -step[:-2])
        torch.testing.assert_close(out[-2:], step[-2:])

    def test_invalid_inputs_and_overflow(self):
        s = torch.ones(2, 4)
        p = torch.ones(4)
        for args in (
            (s[:1], s[:1], p),
            (s[:0], s[:0], p),
            (s[:, :3], s[:, :3], p[:3]),
            (s, s[:1], p),
            (s, s, p[None]),
            (s, s, p * 0),
            (s, s.double(), p),
            (s, s, p.double()),
            (s.half(), s.half(), p.half()),
            (s, None, p),
            (s.to_sparse(), s, p),
            (s, s.to("meta"), p),
            (s * torch.nan, s, p),
            (s, s * torch.inf, p),
            (s, s, p * torch.nan),
        ):
            with self.assertRaises(ValueError):
                reflect(*args)
        for dtype in (torch.float32, torch.float64):
            state = torch.zeros(2, 4, dtype=dtype)
            step = (
                torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=dtype)
                * torch.finfo(dtype).max
            )
            with self.assertRaises(ArithmeticError):
                reflect(state, step, torch.tensor([1, 0.5, 0, 0], dtype=dtype))
