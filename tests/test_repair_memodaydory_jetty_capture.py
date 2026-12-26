"""JETTY independent toy tests. No generator, weights or device access."""

import contextlib
import io
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_jetty_capture as jetty
    import rtm_repair_memodaydory_model as reference


def toy(width=7, features=4):
    rng = torch.Generator().manual_seed(6623)

    def r(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    n, t = 4, 16
    q = reference.unit(r(n, t, width))
    k = reference.unit(r(n, t, 3, width))
    v = r(n, t, 3, features)
    decay = -r(n, t).abs() / 7
    beta = r(n, t, 3).sigmoid()
    pos = torch.tensor([[1, 3, 6, 10], [2, 5, 9, 13], [1, 5, 10, 15], [3, 6, 8, 14]])
    scale = torch.tensor(0.7, dtype=torch.float64)
    return (q, k, v, decay, beta), pos, scale


def explicit_history(data, positions, scale, clause, sign, soft):
    """One row of a Python-list recurrence, independent of torch math."""
    q, k, v, decay, beta = (x.tolist() for x in data)
    _, a, b, last = positions
    stop = (a, b)[clause]
    d, f = len(q[0]), len(v[0][0])
    state = [[0.0] * f for _ in range(d)]
    reads, states = [], []
    active = False
    for t in range(last + 1):
        state = [[math.exp(decay[t]) * u for u in row] for row in state]
        for j in range(3):
            value = list(v[t][j])
            if t == stop and j == 2:
                active = soft
                value = [u + 4 * scale * sign * (-1) ** p for p, u in enumerate(value)]
            key = k[t][j]
            residual = [
                u - sum(key[i] * state[i][p] for i in range(d))
                for p, u in enumerate(value)
            ]
            factor = beta[t][j]
            if active:
                factor /= math.sqrt(1 + sum(z * z for z in residual) / (f * scale**2))
            for i in range(d):
                for p in range(f):
                    state[i][p] += factor * key[i] * residual[p]
        if t in (a, b, last):
            states.append([list(row) for row in state])
        if t in (b, last):
            reads.extend(
                sum(q[t][i] * state[i][p] for i in range(d)) / math.sqrt(d)
                for p in range(f)
            )
    return tuple(torch.tensor(vals, dtype=torch.float64) for vals in (reads, states))


@unittest.skipIf(torch is None, "requires torch")
class Jetty(unittest.TestCase):
    def test_independent_scalar_recurrence_and_endpoint_order(self):
        data, pos, scale = toy()
        y, states = jetty._dense(data, pos, scale)
        for r in range(len(pos)):
            for col, mode in enumerate(jetty._MODES):
                expected = explicit_history(
                    [x[r] for x in data], pos[r].tolist(), float(scale), *mode
                )
                for value, ref in zip(
                    (y[r, col], states[r, col]), expected, strict=True
                ):
                    torch.testing.assert_close(value, ref, rtol=0, atol=1e-12)
        # A late write must leave the first endpoint untouched, including
        # the pre-write updates in a token whose third update is changed.
        for col in (3, 4, 7, 8):
            self.assertTrue(torch.equal(states[:, 0, 0], states[:, col, 0]))
        self.assertFalse(torch.equal(states[:, 0, 0], states[:, 5, 0]))

    def test_fixed_against_independent_triangular_solve(self):
        data, pos, scale = toy()
        q, k, v, decay, beta = data
        y, _ = jetty._dense(data, pos, scale)
        n = len(pos)
        rows = torch.arange(n)

        # parallel() normalizes its inputs. Recover the pre-normalized
        # factor on each short random vector without changing q or k.
        def unnormalize(x):
            return x * (1e-6 / (1 - x.square().sum(-1, keepdim=True))).sqrt()

        for col, (clause, sign, _) in enumerate(jetty._MODES[:5]):
            changed = v.clone()
            changed[rows, pos[:, clause + 1], 2] += (
                4 * scale * sign * v.new_tensor([1, -1, 1, -1])
            )
            full = reference.parallel(
                unnormalize(q)[:, :, None],
                unnormalize(k)[:, :, :, None],
                changed[:, :, :, None],
                decay[..., None],
                beta[..., None],
            )
            answer = full[rows[:, None], pos[:, 2:], 0].flatten(1)
            torch.testing.assert_close(y[:, col], answer, atol=1e-12, rtol=0)

    def test_native_width_changed_restored_and_folded(self):
        data, pos, scale = toy(64, 32)
        with torch.inference_mode():
            result = jetty._batch(data, pos, scale, replay=True)
        self.assertEqual(result["base"].shape, (4, 64))
        self.assertEqual(result["soft"].shape, (4, 2, 2, 64))
        self.assertEqual(result["changed"].tolist(), [[4, 4], [4, 4]])
        self.assertTrue(result["replay"].item())
        self.assertLess(float(result["maxReadError"]), 1e-12)
        self.assertLess(float(result["maxStateError"]), 1e-12)
        self.assertGreater(float(result["maxSuppressionChange"]), 1e-5)
        torch.testing.assert_close(result["soft"], result["folded"], atol=1e-12, rtol=0)

    def test_padding_invariance_and_expansion_never_consumes_dense(self):
        data, pos, scale = toy()
        altered = [x.clone() for x in data]
        padding = torch.arange(data[0].shape[1]) > pos[:, 3, None]
        altered[2][padding] += 1e3
        altered[3][padding] = -1e4
        with patch.object(
            jetty, "_dense", side_effect=AssertionError("Dense fallback")
        ):
            original = jetty._expanded(data, pos, scale)
            modified = jetty._expanded(altered, pos, scale)
        for x, y in zip(original, modified, strict=True):
            torch.testing.assert_close(x, y, atol=1e-12, rtol=0)

    def test_train_scale_and_compact_capture(self):
        data, pos, _ = toy()
        q, k, v, decay, beta = data
        n, t, _ = q.shape
        v[:2] = 2
        v[2:] = 17
        v[torch.arange(t) > pos[:, 3, None]] = 42
        h5 = torch.arange(n * t * 5, dtype=torch.float32).reshape(n, t, 5)
        h6 = 1 - h5
        text = jetty._text(h5, h6, pos)
        self.assertEqual(text.shape, (n, 2, 4, 5))
        for r, spans in enumerate(pos.tolist()):
            for clause in (0, 1):
                start, end = spans[clause : clause + 2]
                expected = torch.stack(
                    [
                        part
                        for x in (h5[r], h6[r])
                        for part in (x[start + 1 : end + 1].mean(0), x[end])
                    ]
                )
                torch.testing.assert_close(text[r, clause], expected.double())

        def mock(net, batch, positions):
            i = batch[:, 0]
            return text[i], tuple(x[i] for x in (q, k, v, decay, beta))

        batch = torch.arange(n)[:, None].expand(n, t)
        log = io.StringIO()
        with (
            patch.multiple(jetty, _N=n, _BATCH=2, _TRAIN=2, _prepare=mock),
            contextlib.redirect_stdout(log),
        ):
            result = jetty._collect(None, batch, pos)
        self.assertEqual(result["scale"].item(), 2)
        self.assertEqual(log.getvalue().count("completed batch"), 2)
        self.assertEqual(
            set(result),
            {
                "base",
                "text",
                "soft",
                "folded",
                "fixed",
                "changed",
                "replay",
                "scale",
                "maxStateError",
                "maxReadError",
                "maxSuppressionChange",
            },
        )

    def test_token_spans(self):
        class ToyTokenizer:
            def encode(self, text, *, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("Unexpected extra tokens")
                return SimpleNamespace(ids=[ord(c) for c in text])

        rows = [[str(i), "ab", "cde", "tail"] for i in range(192)]
        ids, pos, lengths = jetty.segments(ToyTokenizer(), rows)
        self.assertEqual(ids[0, :11].tolist(), [1, *map(ord, "0abcdetail")])
        self.assertEqual(pos[0].tolist(), [1, 3, 6, 10])
        self.assertEqual(pos[-1].tolist(), [3, 5, 8, 12])
        self.assertTrue(torch.equal(lengths, pos[:, 3] + 1))
        for bad in (
            ["x", "a", "bc", "tail"],
            ["x", "ab", "c", "tail"],
            ["x", "ab", "cd", "qqq"],
        ):
            with self.assertRaises(ValueError):
                jetty.segments(ToyTokenizer(), [bad, *rows[1:]])
