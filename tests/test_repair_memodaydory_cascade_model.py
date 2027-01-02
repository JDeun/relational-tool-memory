"""Two-stage decisions on compacted states, including both recurrent seams."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cascade_model as model
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_cascade_check import forward
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class CascadeCheck(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    @staticmethod
    def net(end):
        prev, _, w = readers(torch.float64, end)
        return model.Cascade(prev.c, prev.w), w

    def cleared(self, net):
        for key in (
            "_plan",
            "_recall_request",
            "_recall_trace",
            "_encoded",
            "_ids",
            "_marks",
            "_snapshot",
        ):
            self.assertIsNone(getattr(net, key))
        self.assertFalse(net._active)

    def test_all_or_none(self):
        net, w = self.net(47)
        theta = w.new_zeros(9)
        for c, j in ((0, 51), (-0.25, 42), (0.25, 42)):
            theta[-1] = c
            for mode in model.MODES:
                args = self.ids, self.loc, w, theta, mode
                result = net.cascade(*args)
                self.assertTrue((result[1] == j).all())
                torch.testing.assert_close(
                    result, forward(net.c, net.w, *args), atol=1e-12, rtol=1e-12
                )
                self.cleared(net)

    def test_singletons_survive_both_cuts(self):
        # Force selection to test the mapping itself independently of the head.
        actual = model.decide
        for end in (6, 42, 43, 46, 47, 50):
            net, w = self.net(end)
            theta = w.new_zeros(9)
            full = net.cascade(self.ids, self.loc, w, theta, "zero")
            pending = iter(([1, 2, 4, 5, 7], [1, 5], []))
            calls = []

            def forced(
                rows, scores, gate, *, adjust, final, calls=calls, pending=pending
            ):
                calls.append(rows.tolist())
                b, _, t, u = actual(rows, scores, gate, adjust=adjust, final=final)
                return (
                    b,
                    ~torch.isin(rows, torch.tensor(next(pending), dtype=torch.long)),
                    t,
                    u,
                )

            with patch.object(model, "decide", forced):
                outcome = net.cascade(self.ids, self.loc, w, theta, "zero")
            self.assertEqual(calls, [list(range(8)), [1, 2, 4, 5, 7], [1, 5]])
            self.assertEqual(outcome[1].tolist(), [42, 51, 46, 42, 46, 51, 42, 46])
            torch.testing.assert_close(
                outcome[3][[1, 5]], full[3][[1, 5]], atol=1e-12, rtol=1e-12
            )
            self.cleared(net)

    def test_reverse_write_only(self):
        net, w = self.net(45)
        theta = torch.linspace(-0.18, 0.2, 9, dtype=w.dtype)
        theta[-1] = 0
        arms = []
        for mode in model.MODES:
            args = self.ids, self.loc, w, theta, mode
            obs = net.cascade(*args)
            torch.testing.assert_close(
                obs, forward(net.c, net.w, *args), rtol=1e-12, atol=1e-12
            )
            self.cleared(net)
            arms.append(obs)
        learned, plain, direct, reverse, zero = arms
        self.assertTrue(torch.equal(learned[-1], -reverse[-1]))
        self.assertTrue(learned[-1].ne(0).any())
        self.assertFalse(zero[-2].ne(0).any())
        for other in (plain, direct, reverse):
            self.assertTrue(torch.equal(learned[-2], other[-2]))
            self.assertTrue(torch.equal(learned[1] == 42, other[1] == 42))

    def test_cleanup_after_error(self):
        net, w = self.net(48)
        theta = w.new_zeros(9)
        args = self.ids, self.loc, w, theta, "learned"
        with (
            patch.object(model, "narrow", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            net.cascade(*args)
        self.cleared(net)
        for weight, vec, mode in (
            (w, theta[:7], "direct"),
            (w[:12], theta, "reverse"),
            (w, theta, "xxx"),
            (w * float("nan"), theta, "zero"),
        ):
            with self.assertRaises(ValueError):
                net.cascade(self.ids, self.loc, weight, vec, mode)
        valid = net.cascade(*args)
        torch.testing.assert_close(
            valid, forward(net.c, net.w, *args), rtol=1e-12, atol=1e-12
        )
        self.cleared(net)
