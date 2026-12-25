"""Full causal toy states as an oracle for the two compact crossing cuts."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_crossing_model as model
    import torch.nn.functional as F
    from rtm_repair_memodaydory_model import Dory, recurrent
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


def synthetic_plan(h, probe, shared, weight, theta, mode):
    """Use visibly different rowwise shadow and scalar values even on singletons."""
    shadow = torch.arange(h.numel(), dtype=h.dtype).reshape_as(h) / 32
    shift = torch.arange(1, 9, dtype=h.dtype) / 10
    direction = {"learned": 1, "reverse": -1}.get(mode, 0)
    return h.new_zeros(4), direction * shadow / 20, shadow, shift


def full(net, ids, loc, delta):
    pos = torch.arange(8), loc[:, 0]

    class Bare(Dory):
        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == 42:
                self.h42 = out[pos]
                out[pos] += delta
            if j == 46:
                self.h46 = out[pos]
            return out

    dense = Bare(net.c, net.w, backend=recurrent)
    initial = dense.encode(ids)
    tail = dense.finish(initial, 1)
    margin = core.margin(dense, tail, pos)
    if 42 < dense.end <= 46:
        # Evaluate the residual carry independently on all original endpoints.
        cond = dense.conditions(1)[0]
        projection = dense.linear("model.state_update.proj", 2 * initial[pos])
        mix = F.softplus(net.w["model.state_update.base_alpha_raw"])
        carry = (
            torch.sigmoid(projection)
            * mix
            * (1 + dense.linear("model.loop_seam.exit_gate", cond))
        )
    else:
        carry = torch.ones_like(dense.h42)
    return dense.h42, dense.h46, margin, carry


@unittest.skipIf(torch is None, "requires torch")
class CrossingRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()
        self.shared = torch.tensor([True, False, True, False])

    def setup_reader(self, end, dtype=torch.float64):
        old, _, w = readers(dtype, end)
        theta = torch.linspace(-0.15, 0.12, 9, dtype=dtype)
        theta[-1] = 0
        return model.Crossing(old.c, old.w), (self.ids, self.loc, self.shared, w, theta)

    def test_compacted_shadow_carry_and_direct_scores(self):
        real = model.decide
        middle = torch.tensor([1, 2, 4, 5, 7])
        last = torch.tensor([1, 5])

        def force(rows, scores, gate, *, adjust, final):
            self.assertFalse(adjust)
            bits, done, sent, used = real(
                rows, scores, gate, adjust=adjust, final=final
            )
            if final:
                self.assertEqual(rows.tolist(), last.tolist())
            elif len(rows) == 8:
                done = ~torch.isin(rows, middle)
            else:
                self.assertEqual(rows.tolist(), middle.tolist())
                done = ~torch.isin(rows, last)
            return bits, done, sent, used

        for end in (6, 42, 43, 46, 47, 50):
            net, args = self.setup_reader(end)
            theta = args[-1]
            h, post, margin, carry = full(
                net, self.ids, self.loc, theta.new_zeros(8, 8)
            )
            for mode in ("plain", "bypass", "direct"):
                with (
                    self.subTest(end=end, mode=mode),
                    patch.object(model, "plan", synthetic_plan),
                    patch.object(model, "decide", force),
                ):
                    bits, exits, sent, used, g, d, shadow, shift, signal, before = (
                        net.crossing(*args, mode)
                    )
                    self.assertEqual(exits.tolist(), [42, 51, 46, 42, 46, 51, 42, 46])
                    torch.testing.assert_close(before, h, rtol=1e-12, atol=1e-12)
                    self.assertFalse(g.any() or sent.any() or d.any())
                    ref = synthetic_plan(h, None, None, None, None, mode)
                    self.assertTrue(torch.equal(shadow, ref[2]))
                    self.assertTrue(torch.equal(shift, ref[3]))
                    states = post + shadow * carry if mode == "bypass" else post
                    s = F.normalize(states, dim=-1) @ theta[:-1] + theta[-1]
                    final = margin.clone()
                    if mode == "direct":
                        s += shift
                        final += shift
                    own = F.normalize(h, dim=-1) @ theta[:-1] + theta[-1]
                    own[middle] = s[middle]
                    own[last] = final[last]
                    s[exits == 42] = 0
                    torch.testing.assert_close(signal, s, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(used, own, rtol=1e-12, atol=1e-12)
                    self.assertTrue(torch.equal(bits, own > 0))

    def test_actual_write_with_unmodified_first_decision(self):
        for end in (42, 43, 47):
            net, args = self.setup_reader(end)
            theta = args[-1]
            theta.mul_(0.1)
            for mode in ("learned", "reverse"):
                with patch.object(model, "plan", synthetic_plan):
                    outcome = net.crossing(*args, mode)
                _, exits, _, used, _, delta, _, _, s, h = outcome
                self.assertTrue((exits == 51).all())
                self.assertTrue(delta.any())
                before, second, final, _ = full(net, self.ids, self.loc, delta)
                torch.testing.assert_close(h, before, rtol=1e-12, atol=1e-12)
                expected = F.normalize(second, dim=-1) @ theta[:-1] + theta[-1]
                torch.testing.assert_close(s, expected, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(used, final, rtol=1e-12, atol=1e-12)
            theta[-1] = 0.7
            with (
                patch.object(model, "plan", synthetic_plan),
                patch.object(core, "margin", side_effect=AssertionError),
            ):
                result = net.crossing(*args, "learned")
            self.assertTrue((result[1] == 42).all())
            self.assertFalse(result[8].any())
            first = F.normalize(result[9], dim=-1) @ theta[:-1] + theta[-1]
            torch.testing.assert_close(result[3], first, rtol=0, atol=0)

    def test_mocked_pair_transfer_and_inherited_read(self):
        net, args = self.setup_reader(43, torch.float32)
        ids, loc, shared, weight, theta = args
        old = model.Cascade(net.c, net.w)
        h = weight.new_zeros(8, 8)
        h[:, 1] = 1
        h[:, 0] = weight.new_tensor([1, 0.1, 0, 0, 0.05, -1, 1, -1])
        theta.zero_()
        theta[0] = 1
        original = Dory.layer

        def override(net, x, j, cond=None):
            out = original(net, x, j, cond)
            if j == 42:
                out[torch.arange(8), loc[:, 0]] = h
            return out

        expected = (
            weight.new_tensor([0.5, 0.25, -1, 0]),
            torch.zeros_like(h),
            torch.zeros_like(h),
            weight.new_zeros(8),
        )
        for mode in model.MODES:
            with (
                patch.object(Dory, "layer", override),
                patch.object(model, "plan", return_value=expected) as mocked,
            ):
                outcome = net.crossing(*args, mode)
            mocked.assert_called_once()
            observed = mocked.call_args.args
            torch.testing.assert_close(
                observed[:5], (h, net._probe(h), shared, weight, theta), rtol=0, atol=0
            )
            self.assertEqual(observed[5], mode)
            torch.testing.assert_close(outcome[4:8], expected, rtol=0, atol=0)
            self.assertTrue(torch.equal(outcome[9], h))
            early = outcome[1] == 42
            self.assertFalse(outcome[8][early].any())
            self.assertEqual(outcome[2].nonzero().flatten().tolist(), [1, 4])
            self.assertFalse(outcome[0][[1, 4]].any())
            self.assertTrue((outcome[3][[1, 4]] > 0).all())
        other = ids, loc, weight, theta, "learned"
        torch.testing.assert_close(
            net.cascade(*other), old.cascade(*other), rtol=0, atol=0
        )

    def test_bad_inputs_reentry_and_restart(self):
        net, args = self.setup_reader(46)
        ids, loc, shared, w, theta = args
        for invalid in (
            (shared, w, theta, "bad"),
            (shared.int(), w, theta, "learned"),
            (shared[:2], w, theta, "reverse"),
            (shared, w.float(), theta, "off"),
            (shared, w * torch.nan, theta, "zero"),
            (shared, w, theta.to("meta"), "bypass"),
            (shared, w, theta.to_sparse(), "direct"),
            (shared, w, theta[:-1], "plain"),
        ):
            with self.assertRaises(ValueError):
                net.crossing(ids, loc, *invalid)
        with (
            patch.object(
                model, "plan", side_effect=lambda *_: net.crossing(*args, "plain")
            ),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.crossing(*args, "plain")
        with (
            patch.object(model, "plan", synthetic_plan),
            patch.object(model, "decide", side_effect=RuntimeError("bad decision")),
            self.assertRaisesRegex(RuntimeError, "bad decision"),
        ):
            net.crossing(*args, "bypass")
        for key in (
            "_plan",
            "_recall_request",
            "_recall_trace",
            "_encoded",
            "_ids",
            "_marks",
        ):
            self.assertIsNone(getattr(net, key))
        self.assertFalse(net._active)
        with patch.object(model, "plan", synthetic_plan):
            retry = net.crossing(*args, "plain")
        self.assertTrue((retry[1] >= 42).all())
