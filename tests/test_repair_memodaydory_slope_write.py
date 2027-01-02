"""Independent full-length replay and output controls on toy Dory weights."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_bridge_model import Bridge
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_slope_write import MODES, Writer
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


def make(dtype, end=6):
    source, _, _ = readers(dtype, end)
    net = Writer(source.c, source.w)
    relation = torch.zeros(18, dtype=dtype)
    relation[-1] = -0.5
    theta = torch.zeros(9, dtype=dtype)
    theta[-1] = 0.75  # Deliberately strong, with the same sign for every pair.
    vector = torch.arange(1, 9, dtype=dtype)
    vector /= vector.norm()
    direct = torch.linspace(-0.02, 0.1, 8, dtype=dtype)
    mean = torch.tensor(-0.15, dtype=dtype)
    return net, (*batch(), relation, theta, vector, direct, mean)


def dense(net, ids, loc, delta):
    rows, last = torch.arange(8), loc[:, 0]

    class Full(Dory):
        def layer(self, x, j, cond=None):
            y = super().layer(x, j, cond)
            if j == 42:
                y[rows, last] += delta
            return y

    with torch.no_grad():
        full = Full(net.c, net.w, backend=recurrent)
        logits = full.logits(ids, 1)[rows, last]
        return logits[:, core.YN[0]] - logits[:, core.YN[1]]


@unittest.skipIf(torch is None, "requires torch")
class SlopeWriter(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def clean(self, net):
        self.assertFalse(net._active)
        for key in (
            "_writer_request",
            "_writer_trace",
            "_recall_request",
            "_recall_trace",
            "_bridge_request",
            "_bridge_trace",
            "_marks",
            "_encoded",
            "_snapshot",
        ):
            self.assertIsNone(getattr(net, key), key)

    def test_all_paths_and_full_seam(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            for end in (6, 43, 48):
                net, args = make(dtype, end)
                ids, loc, _, _, vector, direct, mean = args
                base, source, *_ = Bridge(net.c, net.w).recall(ids, loc, None, "base")
                lengths = source.norm(dim=1).reshape(4, 2)
                budget = 0.025 * lengths.amin(1).repeat_interleave(2)
                for mode in MODES:
                    with self.subTest(precision=dtype, end=end, path=mode):
                        out = net.write(*args, mode)
                        self.clean(net)
                        self.assertTrue(
                            all(not t.requires_grad and t.dtype == dtype for t in out)
                        )
                        final, h, delta, raw, gate, tail, o, a = out
                        self.assertEqual(raw.shape, (4,))
                        self.assertEqual(final.shape, (8,))
                        self.assertTrue(torch.equal(h, source))
                        self.assertTrue(torch.equal(gate, raw))
                        self.assertTrue((o == 0.75).all())
                        self.assertTrue((gate == (0 if mode == "zero" else -0.5)).all())
                        expected = (
                            torch.zeros_like(budget) if mode == "zero" else budget
                        )
                        torch.testing.assert_close(a, expected)
                        if mode in ("learned", "reverse"):
                            change = (
                                budget[:, None]
                                * vector
                                * (1 if mode == "learned" else -1)
                            )
                            torch.testing.assert_close(delta, change)
                            reference = dense(net, ids, loc, change)
                            torch.testing.assert_close(
                                tail, reference, rtol=tol, atol=tol
                            )
                            self.assertFalse(torch.equal(tail, base))
                        else:
                            self.assertFalse(delta.any())
                            self.assertTrue(torch.equal(tail, base))
                        if mode == "average":
                            adjustment = budget * mean
                        elif mode == "proxy":
                            adjustment = budget * ((h @ direct) / h.norm(dim=1))
                        elif mode == "vote":
                            adjustment = torch.full_like(base, 0.2)
                        else:
                            self.assertTrue(torch.equal(final, tail))
                            continue
                        torch.testing.assert_close(
                            final, base + adjustment, rtol=tol, atol=tol
                        )

    def test_positive_gate_uses_opposite_polarities(self):
        net, args = make(torch.float64)
        ids, loc, relation, theta, vector, *_ = args
        _, source, *_ = net.recall(ids, loc, None, "base")
        theta[:-1] = source[0] - source[1]
        theta.requires_grad_()
        with torch.no_grad():
            direction = source / source.norm(dim=1, keepdim=True)
            o = direction @ theta[:-1] + theta[-1]
        self.assertNotEqual(float(o[0]), float(o[1]))
        for raw in (0.25, 1.75):
            relation[-1] = raw
            result = net.write(*args, "learned")
            _, _, delta, score, gate, _, orientation, amplitude = result
            torch.testing.assert_close(o, orientation)
            self.assertTrue((score == raw).all() and (gate == min(raw, 1)).all())
            self.assertTrue(all(not t.requires_grad for t in result))
            reverse = net.write(*args, "reverse")
            self.assertTrue(torch.equal(reverse[2], -delta))
            self.assertTrue(torch.equal(reverse[-1], amplitude))
            for first in range(0, 8, 2):
                second = first + 1
                polarity = int(o[first] > o[second]) - int(o[first] < o[second])
                value = (
                    0.05
                    * min(source[first].norm(), source[second].norm())
                    * min(raw, 1)
                    * polarity
                )
                torch.testing.assert_close(amplitude[first], value)
                torch.testing.assert_close(delta[first], value * vector)
                torch.testing.assert_close(delta[second], -value * vector)

    def test_abstentions_and_exact_ties(self):
        net, args = make(torch.float32)
        base, *_ = net.recall(*args[:2], None, "base")
        # A positive active relation with tied orientation has zero polarity.
        for value in (-0.249, 0.0, 0.25):
            args[2][-1] = value
            for mode in MODES:
                final, _, delta, _, gate, tail, _, amplitude = net.write(*args, mode)
                self.assertFalse(delta.any() or amplitude.any())
                self.assertEqual(bool(gate.any()), value == 0.25 and mode != "zero")
                for t in (final, tail):
                    self.assertTrue(
                        torch.equal(t.view(torch.int32), base.view(torch.int32))
                    )

    def test_rejection_and_cleanup(self):
        net, args = make(torch.float32)
        expected = net.write(*args, "learned")
        for i, bad in (
            (0, args[0].float()),
            (1, args[1][:5]),
            (2, args[2][:-1]),
            (3, args[3].double()),
            (4, args[4] * 1.25),
            (5, args[5] * torch.nan),
            (6, args[6].reshape(1)),
            (6, 1.0),
            (7, "unknown"),
        ):
            mutation = [*args, "learned"]
            mutation[i] = bad
            with self.subTest(index=i), self.assertRaises(ValueError):
                net.write(*mutation)
            self.clean(net)
        ordinary = net.layer

        def nested(x, j, cond=None):
            if j == 44:
                net.write(*args, "reverse")
            return ordinary(x, j, cond)

        with (
            patch.object(net, "layer", nested),
            self.assertRaisesRegex(RuntimeError, "Overlapping"),
        ):
            net.write(*args, "learned")
        self.clean(net)
        for a, b in zip(net.write(*args, "learned"), expected, strict=True):
            self.assertTrue(torch.equal(a, b))
