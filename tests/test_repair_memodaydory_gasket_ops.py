"""Small hand-constructed GASKET systems. No benchmark panel or checkpoint."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gasket_ops as ops
    import rtm_repair_memodaydory_model as model


def _tiny(length=3):
    # Two distinct key heads, two value heads per key, two updates per token.
    x = torch.tensor
    kw = {"dtype": torch.float64}
    q = x([[[1, 2], [-1, 0.5]]], **kw).repeat(1, length, 1, 1)
    k = x([[[[1, -1], [2, 1]], [[1, 0.5], [3, -2]]]], **kw).repeat(1, length, 1, 1, 1)
    v = x(
        [[[[1, -1], [0, 2], [1, 5], [3, -2]], [[1, 0], [2, 4], [-1, 1], [6, 3]]]], **kw
    ).repeat(1, length, 1, 1, 1)
    rate = x([[-0.01, 0, -0.12, -0.3]], **kw).repeat(1, length, 1)
    beta = x([[[0.5, 0.75, 1, 0], [0.8, 0.1, 0.3, 0.7]]], **kw).repeat(1, length, 1, 1)
    return q, k, v, rate, beta


@unittest.skipIf(torch is None, "requires torch")
class GasketOps(unittest.TestCase):
    def test_causal_and_head_alignment(self):
        first = _tiny()
        second = [z.flip(1) * 0.4 for z in first]
        data = [torch.cat(pair) for pair in zip(first, second, strict=True)]
        data[2][0, -1] *= -3
        data[1][1, 0, 1] = 0
        ref = model.recurrent(*data)
        for mode in ("baseline", "scaled", "shared", "chunk"):
            out = ops.solve(mode, *data)
            torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
            small = [v[:, :1] for v in data]
            torch.testing.assert_close(
                ops.solve(mode, *small), ref[:, :1], rtol=1e-12, atol=1e-12
            )

    def test_clock_boundaries(self):
        for span in (0, 32, 32.125):
            data = _tiny()
            rate = data[3]
            rate.zero_()
            rate[:, 0] = -45  # First decay acts on zero, not part of the range.
            rate[:, -1, 2] = -span
            ref = model.recurrent(*data)
            for mode in ("scaled", "shared", "chunk"):
                with patch.object(model, "parallel", wraps=model.parallel) as original:
                    out = ops.solve(mode, *data)
                    self.assertEqual(original.call_count, int(span > 32))
                    torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)

    def test_uneven_chunks_carry_before_first_decay(self):
        # The tail has no innovations of its own. Reading zeros there would
        # expose either a reset or a missing update at the chunk boundary.
        data = _tiny(67)
        data[3].zero_()
        data[3][:, 32] = torch.tensor([-0.3, -0.5, -0.7, -1])
        data[3][:, 64] = -0.4
        data[4][:, 32:] = 0
        ref = model.recurrent(*data)
        self.assertGreater(ref[:, 64:].abs().max().item(), 0.01)
        torch.testing.assert_close(
            ops.solve("chunk", *data), ref, rtol=1e-12, atol=1e-12
        )
        # Include a nonzero update in the second block to check K @ state.
        data[4][:, 33] = 0.75
        torch.testing.assert_close(
            ops.solve("chunk", *data), model.recurrent(*data), rtol=1e-12, atol=1e-12
        )

    def test_guard_applies_to_each_block_and_falls_back_whole(self):
        data = [v.float() for v in _tiny(35)]
        data[3].zero_()
        data[3][:, 32] = -41
        with patch.object(model, "parallel", wraps=model.parallel) as original:
            got = ops.solve("chunk", *data)
            original.assert_not_called()
            ref = model.recurrent(*[v.double() for v in data])
            torch.testing.assert_close(got, ref.float(), atol=1e-5, rtol=1e-5)
        data[3][:, 34, 1] = -33
        with patch.object(model, "parallel", wraps=model.parallel) as original:
            got = ops.solve("chunk", *data)
            original.assert_called_once()
            self.assertIs(original.call_args.args[0], data[0])
        torch.testing.assert_close(got, model.parallel(*data), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            ops.solve("unknown", *data)
