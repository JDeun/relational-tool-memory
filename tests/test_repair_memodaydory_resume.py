"""Small deterministic GDP states, independent of registered synthetic runs."""

import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_resume as resume

METHODS = ("transport", "dense", "sparse")


def _toy(dtype, length=14):
    """Adjacent value heads share keys, with a nonsquare 3-by-2 state."""
    b, t, m, h, n, d, f = 2, length + 3, 3, 2, 4, 3, 2

    def pattern(*shape):
        return torch.arange(math.prod(shape), dtype=dtype).reshape(shape)

    q = (pattern(b, t, h, d) % 11 - 5) / 4
    k = (pattern(b, t, m, h, d) % 13 - 6) / 7
    v = (pattern(b, t, m, n, f) % 17 - 8) / 3
    log_g = -(pattern(b, t, n) % 7) / 11
    beta = (pattern(b, t, m, n) % 9) / 8
    return q, k, v, log_g, beta


def _reference(inputs, index=None, replacement=None):
    """Replay independent value heads with explicit affine state transforms."""
    q, k, v, log_g, beta = inputs
    b, t, h, d = q.shape
    _, _, m, n, f = v.shape
    state = q.new_zeros((b, n, d, f))
    identity = torch.eye(d, dtype=q.dtype)
    groups = torch.arange(n) // (n // h)
    for i in range(t - 3):
        state = state * log_g[:, i, :, None, None].exp()
        if i == index and replacement is None:
            continue
        values = replacement if i == index else v[:, i]
        for j in range(m):
            key = k[:, i, j][:, groups]
            key = key / torch.sqrt(key.square().sum(-1, keepdim=True) + 1e-6)
            column = key.unsqueeze(-1)
            scaled = beta[:, i, j, :, None, None] * column
            decay = identity - scaled @ column.transpose(-1, -2)
            state = decay @ state + scaled @ values[:, j, :, None, :]
    return state


@unittest.skipIf(torch is None, "requires torch")
class Resume(unittest.TestCase):
    def test_grouped_nonsquare_edits_and_rollback(self):
        for dtype, tolerance in ((torch.float32, 5e-5), (torch.float64, 1e-9)):
            inputs = _toy(dtype)
            originals = tuple(x.clone() for x in inputs)
            base = _reference(inputs)
            for method in METHODS:
                with self.subTest(dtype=dtype, method=method):
                    cache = resume.build(inputs, method)
                    self.assertIsInstance(cache, tuple)
                    self.assertTrue(all(isinstance(x, torch.Tensor) for x in cache))
                    snapshot = tuple(x.clone() for x in cache)
                    torch.testing.assert_close(cache[0], base, atol=tolerance, rtol=0)
                    # Probe both sides of the sparse checkpoint, in nonsequential order.
                    for i in (11, 0, 13, 10, 12, 5):
                        other = -inputs[2][:, i] + 0.125
                        original = other.clone()
                        for value in (other, None, inputs[2][:, i]):
                            actual = resume.edit(cache, i, value)
                            expected = _reference(inputs, i, value)
                            torch.testing.assert_close(
                                actual, expected, atol=tolerance, rtol=0
                            )
                            for current, saved in zip(cache, snapshot, strict=True):
                                self.assertTrue(
                                    torch.equal(
                                        current.flatten()
                                        .contiguous()
                                        .view(torch.uint8),
                                        saved.flatten().contiguous().view(torch.uint8),
                                    )
                                )
                        self.assertTrue(torch.equal(other, original))
                    for current, saved in zip(inputs, originals, strict=True):
                        self.assertTrue(torch.equal(current, saved))

    def test_three_writes_interfere_at_the_same_position(self):
        # A replacement changes just the first value. The next two writes
        # each attenuate that change, even though no later token is processed.
        q = torch.zeros((1, 4, 1, 1), dtype=torch.float64)
        k = q.new_ones((1, 4, 3, 1, 1))
        v = torch.zeros_like(k)
        beta = q.new_full((1, 4, 3, 1), 0.5)
        log_g = q.new_zeros((1, 4, 1))
        other = torch.zeros_like(v[:, 0])
        other[:, 0] = 8
        a = 1 / math.sqrt(1 + 1e-6)
        expected = 4 * a * (1 - a * a / 2) ** 2
        for method in METHODS:
            with self.subTest(method=method):
                cache = resume.build((q, k, v, log_g, beta), method)
                self.assertEqual(cache[0].item(), 0)
                self.assertAlmostEqual(
                    resume.edit(cache, 0, other).item(), expected, places=11
                )
                self.assertEqual(resume.edit(cache, 0, None).item(), 0)

    def test_skip_retains_time_and_is_distinct_from_writing_zeros(self):
        q = torch.ones((1, 5, 1, 1), dtype=torch.float64)
        k = q.new_ones((1, 5, 3, 1, 1))
        v = torch.zeros_like(k)
        v[:, 0, 0] = 8
        beta = q.new_zeros((1, 5, 3, 1))
        beta[:, :2, 0] = 1
        log_g = q.new_zeros((1, 5, 1))
        log_g[:, 1] = math.log(0.25)
        for method in METHODS:
            with self.subTest(method=method):
                cache = resume.build((q, k, v, log_g, beta), method)
                skipped = resume.edit(cache, 1, None)
                written = resume.edit(cache, 1, torch.zeros_like(v[:, 1]))
                self.assertAlmostEqual(
                    skipped.item(), 2 / math.sqrt(1 + 1e-6), places=11
                )
                self.assertLess(abs(written.item()), 1e-5)

    def test_complete_forgetting_and_no_continuation_leakage(self):
        inputs = _toy(torch.float64, length=4)
        inputs[3][:, 3] = -1000
        alternate = tuple(x.clone() for x in inputs)
        alternate[2][:, -3:] = 100
        expected = _reference(inputs)
        for method in METHODS:
            with self.subTest(method=method):
                for original in (inputs, alternate):
                    cache = resume.build(original, method)
                    for state in (cache[0], resume.edit(cache, 2, None)):
                        torch.testing.assert_close(state, expected, atol=1e-9, rtol=0)

    def test_invalid_edits(self):
        inputs = _toy(torch.float64, length=3)
        value = inputs[2][:, 0].clone()
        for method in METHODS:
            cache = resume.build(inputs, method)
            for i in (-1, 3, 5):
                with (
                    self.subTest(method=method, index=i),
                    self.assertRaises(ValueError),
                ):
                    resume.edit(cache, i, None)
            for bad in (value.float(), value[:, :2], value[..., :1], value[0]):
                with (
                    self.subTest(method=method, shape=bad.shape),
                    self.assertRaises(ValueError),
                ):
                    resume.edit(cache, 1, bad)
