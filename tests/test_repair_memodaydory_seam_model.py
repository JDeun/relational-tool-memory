"""Single-repeat exit storage and bit parity checks with tiny random Dory."""

import unittest
import weakref
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_cut_model import Cut
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_seam_model import Remat, remat_exit


@unittest.skipIf(torch is None, "requires torch")
class SeamTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def identical(self, left, right):
        self.assertEqual(left.dtype, right.dtype)
        self.assertTrue(
            torch.equal(
                left.contiguous().view(torch.uint8),
                right.contiguous().view(torch.uint8),
            )
        )

    def test_doubled_input_lifetime_and_retained_rows(self):
        class Tracked(Remat):
            def layer(self, x, j, cond=None):
                self.visits.append((j, len(x)))
                if j == self.start:
                    self.first = weakref.ref(x)
                if j == self.start + 1:
                    self.released = self.first() is None
                return super().layer(x, j, cond)

            def linear(self, name, x):
                if name == "model.state_update.proj":
                    self.projections.append((tuple(x.shape), self.n_unique))
                return super().linear(name, x)

        cases = (
            (5, 14, [3]),
            (5, 20, [0, 1, 2, 5, 7]),
            (20, 37, []),
            (20, 37, [1, 2, 3, 5]),
            (34, 38, [1, 4, 6]),
            (34, 42, list(range(8))),
            (42, 49, []),
            (42, 49, [1]),
        )
        for dtype, seed in ((torch.float32, 775501), (torch.float64, 775502)):
            cfg, w, ids, loc, heads = fixture(dtype, seed)
            net = Tracked(cfg, w)
            full = Cut(cfg, w)

            def write(j, h, heads=heads):
                return h.norm(dim=-1, keepdim=True) * 0.025 * heads[2]

            for source, exit_layer, chosen in cases:
                with self.subTest(
                    dtype=dtype, source=source, exit_layer=exit_layer, chosen=chosen
                ):
                    net.visits, net.projections, net.released = [], [], False
                    mask = torch.tensor([i in chosen for i in range(8)])
                    traces = []

                    def select(j, h, mask=mask, traces=traces):
                        traces.append(h)
                        return mask

                    args = ids, loc, source, exit_layer, write, select
                    expected = full.cut(*args)
                    keep, margin = net.cut(*args)
                    self.assertEqual(keep.tolist(), chosen)
                    self.identical(keep, expected[0])
                    self.identical(margin, expected[1])
                    self.identical(traces[0], traces[1])
                    self.assertTrue(net.released)
                    self.assertEqual(
                        net.visits,
                        [
                            (j, 8 if j <= exit_layer else len(chosen))
                            for j in range(52)
                            if j <= exit_layer or chosen
                        ],
                    )
                    self.assertEqual(
                        len(net.projections), int(bool(chosen) or exit_layer >= net.end)
                    )
                    for shape, count in net.projections:
                        self.assertEqual(shape, (count, 8))
                    self.assertIsNone(net._encoded)
                    self.assertIsNone(net._cut_request)

    def test_private_residual_only(self):
        for dtype, seed in ((torch.float32, 775503), (torch.float64, 775504)):
            cfg, w, ids, loc, _ = fixture(dtype, seed)
            net = Remat(cfg, w)
            state = net.encode(net.prepare(ids, loc))
            cond = net.conditions(1)[0]
            x = state.roll(1, dims=2)
            net._active = True
            originals = [
                t.clone() for t in (state, cond, net.gather, net._restore, net._pad)
            ]
            scale = torch.nn.functional.softplus(w["model.state_update.base_alpha_raw"])
            step = (
                torch.sigmoid(net.linear("model.state_update.proj", state + state))
                * scale
            )
            proposal = state + step * (x - state)
            reference = state + (
                net.linear("model.loop_seam.exit_gate", cond) + 1.0
            ) * (proposal - state)
            got = remat_exit(net, x, state, cond)
            self.assertIs(got, x)
            self.identical(got, reference)
            for a, b in zip(
                originals,
                (state, cond, net.gather, net._restore, net._pad),
                strict=True,
            ):
                self.identical(a, b)

    def test_alias_rejection_and_ordinary_suffix(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 775505)
        net = Remat(cfg, w)
        state = net.encode(net.prepare(ids, loc))
        cond = net.conditions(1)[0]
        before = state.clone()
        for bad in (
            state,
            state.view_as(state),
            state.double(),
            state[:1].expand_as(state),
            state.clone().requires_grad_(),
        ):
            with self.assertRaises(ValueError):
                remat_exit(net, bad, state, cond)
        self.identical(before, state)
        net._clear()
        args = ids, loc, None, "base", lambda h: torch.arange(8) % 2 == 1
        keep, got = net.suffix(*args)
        self.assertEqual(keep.tolist(), [1, 3, 5, 7])
        self.identical(got, Cut(cfg, w).suffix(*args)[1])
