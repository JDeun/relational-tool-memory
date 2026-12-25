"""Synthetic equivalence checks for scalar projection of paired edits."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_recall_model as recall
    import torch.nn.functional as F
    from rtm_repair_memodaydory_projected_model import projected


@unittest.skipIf(torch is None, "requires torch")
class ProjectedRead(unittest.TestCase):
    def compare(self, h, theta, gate):
        snapshots = [x.clone() for x in (h, theta, gate)]
        edited = h + recall._write(h, gate)
        reference = F.normalize(edited, dim=-1, eps=1e-12) @ theta[:-1] + theta[-1]
        with (
            patch.object(recall, "_write", side_effect=AssertionError),
            patch.object(F, "normalize", side_effect=AssertionError),
        ):
            actual = projected(h, theta, gate)
        eps = 2e-6 if h.dtype == torch.float32 else 1e-12
        torch.testing.assert_close(actual, reference, atol=eps, rtol=eps)
        for x, before in zip((h, theta, gate), snapshots, strict=True):
            self.assertTrue(torch.equal(x, before))
        peer = torch.arange(len(h)) ^ 1
        torch.testing.assert_close(
            projected(h[peer], theta, gate), actual[peer], atol=eps, rtol=eps
        )
        return actual

    def test_random_and_strided_inputs(self):
        rng = torch.Generator().manual_seed(319)
        for dtype in (torch.float32, torch.float64):
            for width in (1, 17, 257, 2048):
                with self.subTest(dtype=dtype, width=width):
                    h = torch.randn(width, 24, dtype=dtype, generator=rng).T
                    theta = torch.randn(width + 1, 2, dtype=dtype, generator=rng)
                    theta /= width**0.5
                    gate = torch.rand(24, dtype=dtype, generator=rng) * 2 - 1
                    self.compare(h, theta[:, 0], gate[::2])

    def test_clips_and_degenerate_pairs(self):
        for dtype in (torch.float32, torch.float64):
            v = torch.tensor([1.0, -2.0, 0.5], dtype=dtype)
            w = v.roll(1)
            z = torch.zeros_like(v)
            pairs = (
                (v, -v),
                (v, v),
                (z, z),
                (v, z),
                (z, -v),
                (v, v + 1e-7 * w),
                (v, v + 0.01 * w),
                (1e-13 * v, 1e-13 * w),
                (1e-31 * v, 1e-31 * w),
                (v * 1e-12, w * 1e7),
                (v * 1e7, w * 1e-12),
            )
            h = torch.stack([row for pair in pairs for row in pair])
            theta = torch.tensor([0.1, -0.7, 0.8, 0.25], dtype=dtype)
            for strength in (-1.0, -0.25, 0.0, 0.25, 1.0):
                with self.subTest(dtype=dtype, strength=strength):
                    gate = torch.full((len(pairs),), strength, dtype=dtype)
                    result = self.compare(h, theta, gate)
                    self.assertTrue((result[[4, 5, 7, 8]] == theta[-1]).all())
                    self.assertEqual(result[2], result[3])

    def test_zero_gate_and_pair_isolation(self):
        h = torch.arange(24, dtype=torch.float64).reshape(8, 3) - 11
        theta = torch.tensor([1.5, -0.5, 1.0, -0.25], dtype=h.dtype)
        gate = torch.tensor([-0.75, 0.0, 0.5, 0.0], dtype=h.dtype)
        mixed = self.compare(h, theta, gate)
        neutral = self.compare(h, theta, torch.zeros_like(gate))
        untouched = (gate == 0).repeat_interleave(2)
        self.assertTrue(torch.equal(mixed[untouched], neutral[untouched]))
        self.assertFalse(torch.equal(mixed, neutral))
        changed = h.clone()
        changed[0] *= -3
        self.assertTrue(torch.equal(mixed[2:], projected(changed, theta, gate)[2:]))

    def test_malformed_and_nonfinite(self):
        h = torch.ones(4, 3)
        theta = torch.ones(4)
        gate = torch.zeros(2)
        for index, invalid in (
            (0, None),
            (0, h[:3]),
            (0, h[:0]),
            (0, h[:, :0]),
            (0, h[None]),
            (0, h.long()),
            (0, h.to_sparse()),
            (0, h.to("meta")),
            (1, theta.tolist()),
            (1, theta[:, None]),
            (1, theta[:-1]),
            (1, theta.to_sparse()),
            (2, gate.to("meta")),
            (2, gate.double()),
            (2, gate[None]),
            (2, gate[:1]),
            (2, gate + 1.001),
            (2, gate - 1.001),
        ):
            args = [h, theta, gate]
            args[index] = invalid
            with self.subTest(index=index), self.assertRaises(ValueError):
                projected(*args)
        for index in range(3):
            for value in (torch.nan, torch.inf, -torch.inf):
                args = [h.clone(), theta.clone(), gate.clone()]
                args[index].view(-1)[1] = value
                with self.assertRaises(ValueError):
                    projected(*args)
