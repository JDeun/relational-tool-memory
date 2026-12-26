"""Small synthetic checks of the independent layer-42 continuation oracle."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_last_check import reference
    from rtm_repair_memodaydory_model import Dory, recurrent
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class FullRead(unittest.TestCase):
    def setUp(self):
        self.ids, loc = batch()
        self.last = loc[:, 0]

    def test_zero_matches_full_sequence_on_both_sides_of_exit(self):
        for dtype in (torch.float32, torch.float64):
            for end in (42, 43, 48):
                with self.subTest(dtype=dtype, end=end):
                    toy, _, _ = readers(dtype, end)
                    net = Dory(toy.c, toy.w, backend=recurrent)
                    expected = net.finish(net.encode(self.ids), 1)[
                        torch.arange(8), self.last
                    ]
                    gate = torch.zeros(4, dtype=dtype)
                    h, delta, final, margins = reference(
                        toy.c, toy.w, self.ids, self.last, gate, yn=(3, 5)
                    )
                    self.assertEqual(h.shape, (8, 8))
                    self.assertFalse(delta.any())
                    torch.testing.assert_close(final, expected, rtol=0, atol=0)
                    logits = net.linear("lm_head", expected)
                    torch.testing.assert_close(margins, logits[:, 3] - logits[:, 5])

    def test_signed_edits_only_reach_endpoints_before_seam(self):
        gate = torch.tensor([1.0, -0.75, 0.0, -0.5], dtype=torch.float64)
        original = Dory.layer
        for end in (42, 43, 48):
            toy, _, _ = readers(gate.dtype, end)
            data = {}

            def inspect(net, x, j, cond=None, data=data):
                if j == 43:
                    data["next"] = x.clone()
                out = original(net, x, j, cond)
                if j == 42:
                    data["before"] = out.clone()
                    data["after"] = out
                return out

            args = toy.c, toy.w, self.ids, self.last
            with patch.object(Dory, "layer", inspect):
                h, d, final, _ = reference(*args, gate)
            idx = torch.arange(8), self.last
            expected = data["before"]
            torch.testing.assert_close(expected[idx], h, atol=0, rtol=0)
            for i, g in enumerate(gate.tolist()):
                a, b = h[2 * i : 2 * i + 2]
                half = (a - b) / 2
                size = min(
                    float(half.norm()), 0.05 * min(float(a.norm()), float(b.norm()))
                )
                expected_delta = g * size * torch.nn.functional.normalize(half, dim=0)
                torch.testing.assert_close(
                    d[2 * i], expected_delta, atol=1e-14, rtol=1e-13
                )
            expected[idx] += d
            torch.testing.assert_close(data["after"], expected, atol=0, rtol=0)
            self.assertEqual(torch.equal(data["next"], expected), end != 43)
            self.assertTrue(torch.equal(d[::2], -d[1::2]))
            self.assertFalse(d[2:6].any())
            self.assertTrue(d[0].any())
            other = reference(*args, -gate)
            self.assertTrue(torch.equal(h, other[0]))
            self.assertTrue(torch.equal(d, -other[1]))
            self.assertFalse(torch.equal(final, other[2]))
            self.assertTrue(torch.equal(final[2:6], other[2][2:6]))

    def test_permuted_pairs_and_reversed_readout(self):
        toy, _, _ = readers(torch.float64, 43)
        gate = torch.tensor([0.2, 0.8, -1.0], dtype=torch.float64)
        ids, last = self.ids[:6], self.last[:6]
        order = torch.tensor([5, 4, 0, 1, 3, 2])
        base = reference(toy.c, toy.w, ids, last, gate)
        swapped = reference(
            toy.c, toy.w, ids[order], last[order], gate[[2, 0, 1]], yn=(2, 1)
        )
        for i, (a, b) in enumerate(zip(base, swapped, strict=True)):
            torch.testing.assert_close(
                b, -a[order] if i == 3 else a[order], rtol=1e-12, atol=1e-12
            )
        single = reference(toy.c, toy.w, ids[:2], last[:2], gate[:1])
        for a, b in zip(base, single, strict=True):
            torch.testing.assert_close(a[:2], b, rtol=1e-12, atol=1e-12)

    def test_input_validation(self):
        toy, _, _ = readers(torch.float32)
        g = torch.ones(4)
        args = self.ids, self.last, g
        for bad in (
            (self.ids[:7], self.last[:7], g),
            (self.ids.int(), self.last, g),
            (-self.ids, self.last, g),
            (self.ids, self.last[:, None], g),
            (self.ids, self.last - 99, g),
            (self.ids, self.last + 99, g),
            (self.ids, self.last, g.double()),
            (self.ids, self.last, g.to_sparse()),
            (self.ids, self.last, g.to("meta")),
            (self.ids, self.last, g[:3]),
            (self.ids, self.last, g * torch.nan),
            (self.ids, self.last, g * 1.01),
            (*args, (1, 1)),
            (*args, (-1, 2)),
            (*args, (0, 999)),
            (*args, (True, 2)),
        ):
            with self.assertRaises(ValueError):
                reference(toy.c, toy.w, *bad)
        with self.assertRaises(ValueError):
            reference({**toy.c, "layer_types": toy.c["layer_types"][:51]}, toy.w, *args)
