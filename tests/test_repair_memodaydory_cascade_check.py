"""Independent synthetic decisions, full-sequence writes and readout checks."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cascade_check as oracle
    from rtm_repair_memodaydory_last_check import reference
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class CascadeOracle(unittest.TestCase):
    def setUp(self):
        self.ids, self.loc = batch()

    def test_each_stage_strict_sign_and_peer_retirement(self):
        first = torch.tensor([0.25, 0.1, 0.1, -0.25, 0.0, 0.0, 0.5, 0.13])
        second = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.28, 0.0, 0.9, 0.1])
        final = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
        g = torch.tensor([0.5, -1.0, 0.5, 0.0])
        for direct in (False, True):
            bits, exits, passed, chosen = oracle._decide(
                first, second, final, g, direct
            )
            self.assertEqual(exits.tolist(), [42, 42, 42, 42, 46, 46, 42, 51])
            self.assertEqual(
                bits.tolist(), [True, False, False, False, True, False, True, False]
            )
            self.assertEqual(passed.nonzero().flatten().tolist(), [1, 2, 5])
            self.assertTrue(torch.equal(chosen[:4], first[:4]))
            expected = torch.tensor([0.35, -0.07]) if direct else second[4:6]
            torch.testing.assert_close(chosen[4:6], expected)
            self.assertEqual(chosen[7].item(), 0.0)

    def test_direct_adjusts_before_second_threshold_and_final_only(self):
        first = torch.zeros(8)
        second = torch.tensor([0.2, -0.2, 0.2, -0.2, 0.3, -0.3, 0.0, 0.0])
        final = torch.tensor([0.9, -0.7] * 4)
        g = torch.tensor([0.5, 0.0, -1.0, 0.5])
        bits, exits, passed, chosen = oracle._decide(first, second, final, g, True)
        self.assertEqual(exits.tolist(), [46, 46, 51, 51, 51, 51, 51, 51])
        self.assertFalse(passed.any())
        torch.testing.assert_close(
            chosen, torch.tensor([0.3, -0.3, 0.9, -0.7, 0.1, 0.1, 1.3, -1.1])
        )
        self.assertTrue(torch.equal(bits, chosen > 0))

    def test_all_weak_reproduce_dense_hidden_edit_and_final_control(self):
        for dtype, end in (
            (torch.float32, 42),
            (torch.float64, 43),
            (torch.float64, 48),
        ):
            toy, _, w = readers(dtype, end)
            w.zero_()
            w[-1] = 0.5
            theta = torch.zeros(9, dtype=dtype)
            args = toy.c, toy.w, self.ids, self.loc
            for mode in oracle.MODES:
                bits, exits, passed, chosen, gate, delta = oracle.forward(
                    *args, w, theta, mode
                )
                self.assertTrue((gate == (0 if mode == "zero" else 0.5)).all())
                signed = (
                    gate
                    if mode == "learned"
                    else -gate
                    if mode == "reverse"
                    else gate * 0
                )
                _, d, _, s = reference(toy.c, toy.w, self.ids, self.loc[:, 0], signed)
                torch.testing.assert_close(delta, d)
                if mode == "direct":
                    m = (s[::2] + s[1::2]) / 2
                    diff = (s[::2] - s[1::2]) * 0.75
                    s = torch.stack((m + diff, m - diff), 1).flatten()
                torch.testing.assert_close(chosen, s)
                self.assertTrue(torch.equal(bits, s > 0))
                self.assertTrue((exits == 51).all())
                self.assertFalse(passed.any())

    def test_prewrite_orientation_and_unreversed_transfer(self):
        toy, _, w = readers(torch.float64, 43)
        w.zero_()
        w[-1] = 1.5
        theta = torch.zeros(9, dtype=w.dtype)
        theta[0] = 1
        layer = oracle.Dory.layer
        seen = []

        def fake(net, x, j, cond=None):
            out = layer(net, x, j, cond)
            if j in (42, 46):
                seen.append(j)
                values = out.new_tensor(
                    [0.6, 0.05, -0.6, -0.1, 0.0, 0.0, 0.8, -0.9]
                    if j == 42
                    else [0.0, 0.0, 0.0, 0.0, 0.08, -0.6, 0.0, 0.0]
                )
                end = out.new_zeros(8, 8)
                end[:, 0] = values
                end[:, 1] = (1 - values.square()).sqrt()
                out[torch.arange(8), self.loc[:, 0]] = end
            return out

        args = toy.c, toy.w, self.ids, self.loc, w, theta
        with patch.object(oracle.Dory, "layer", fake):
            learned = oracle.forward(*args, "learned")
            reverse = oracle.forward(*args, "reverse")
            plain = oracle.forward(*args, "plain")
        self.assertEqual(seen, [42, 46] * 3)
        torch.testing.assert_close(learned[:5], reverse[:5], atol=0, rtol=0)
        torch.testing.assert_close(learned[:5], plain[:5], atol=0, rtol=0)
        self.assertTrue(torch.equal(learned[5], -reverse[5]))
        self.assertTrue(learned[5].any())
        self.assertFalse(plain[5].any())
        self.assertTrue((learned[4] == 1).all())
        self.assertEqual(
            learned[0].tolist(), [True, False, False, True, True, False, True, False]
        )
        self.assertEqual(learned[2].nonzero().flatten().tolist(), [1, 3, 4])
        torch.testing.assert_close(
            learned[3], w.new_tensor([0.6, 0.05, -0.6, -0.1, 0.08, -0.6, 0.8, -0.9])
        )

    def test_validation_and_relation_threshold(self):
        toy, _, w = readers(torch.float32, 6)
        w.zero_()
        theta = torch.zeros(9)
        theta[-1] = -0.25
        args = toy.c, toy.w, self.ids, self.loc
        for x, expected in ((-0.25, -0.25), (0.249, 0.0)):
            w[-1] = x
            bits, exits, passed, chosen, gate, _ = oracle.forward(
                *args, w, theta, "direct"
            )
            self.assertTrue((gate == expected).all())
            self.assertTrue((exits == 42).all())
            self.assertFalse(bits.any() or passed.any())
            self.assertTrue((chosen == -0.25).all())
        for invalid in (
            (w, theta, "bad"),
            (w, theta[:-1], "plain"),
            (w * torch.nan, theta, "zero"),
            (w.double(), theta, "direct"),
            (w, theta, "learned", (1, 1)),
        ):
            with self.assertRaises(ValueError):
                oracle.forward(*args, *invalid)
        bad = self.loc.clone()
        bad[0, 2] -= 1
        with self.assertRaises(ValueError):
            oracle.forward(*args[:3], bad, w, theta, "plain")
