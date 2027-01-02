"""Verify passive prefix reads and independent MLP endpoints on a synthetic Dory."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_grid_model import Grid
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_ladder_model import Ladder
    from rtm_repair_memodaydory_model import Dory


@unittest.skipIf(torch is None, "requires torch")
class LadderTests(unittest.TestCase):
    def setUp(self):
        cfg, w, self.ids, self.loc, _ = fixture(torch.float32, 989723)
        self.net = Ladder(cfg, w, chunk=2)
        self.grid = Grid(cfg, w, chunk=2)
        self.dory = Dory(cfg, w)

    def clean(self):
        self.assertFalse(self.net._active)
        for name in (
            "_marks",
            "_ids",
            "_snapshot",
            "gather",
            "expand",
            "_restore",
            "_pad",
            "_shared",
        ):
            self.assertIsNone(getattr(self.net, name))

    def test_passive_and_early(self):
        net, grid = self.net, self.grid
        trace = {}
        original = grid.layer

        def record(x, j, cond=None):
            y = original(x, j, cond)
            if j in (5, 6, 11, 12, 13):
                trace[f"h{j}"] = grid._last(y)
            return y

        with patch.object(grid, "layer", record):
            grid.training(self.ids, self.loc)
        for method, stop in ((net.capture, 13), (net.early, 5)):
            with (
                patch.object(net, "layer", wraps=net.layer) as calls,
                patch.object(net, "conditions", side_effect=AssertionError),
            ):
                result = method(self.ids, self.loc)
            self.clean()
            self.assertEqual(
                [c.args[1] for c in calls.call_args_list], list(range(stop + 1))
            )
            if stop == 5:
                self.assertTrue(torch.equal(result, trace["h5"]))
            else:
                self.assertEqual(result.keys(), trace.keys())
                for key, h in result.items():
                    self.assertTrue(torch.equal(h, trace[key]))
                    self.assertEqual(h.shape, (8, 8))
                    self.assertEqual(h.dtype, torch.float32)
                for j in (6, 13):
                    torch.testing.assert_close(
                        net.endpoint(result[f"h{j - 1}"], j), result[f"h{j}"]
                    )
                result["h5"].zero_()

    def test_independent_mlp_rows(self):
        rng = torch.Generator().manual_seed(98173)
        for j in (6, 13):
            for n in (1, 3, 8, 15):
                x = torch.randn(n, 16, generator=rng)[:, ::2]
                original = x.clone()
                ref = self.dory.layer(x[:, None], j)[:, 0]
                with patch.object(self.net, "linear", wraps=self.net.linear) as calls:
                    actual = self.net.endpoint(x, j)
                self.assertEqual(
                    [call.args[1].ndim for call in calls.call_args_list], [2, 2]
                )
                torch.testing.assert_close(actual, ref)
                self.assertTrue(torch.equal(x, original))
                original[0].neg_()
                changed = self.net.endpoint(original, j)
                self.assertTrue(torch.equal(actual[1:], changed[1:]))
                self.assertFalse(torch.equal(actual[0], changed[0]))
        self.clean()

    def test_reject_and_restore(self):
        net, ids, loc = self.net, self.ids, self.loc
        h = net.early(ids, loc)
        for bad in (
            None,
            h.double(),
            h[:, 1:],
            h[0],
            h[:, None],
            h + float("inf"),
            h + float("nan"),
        ):
            with self.assertRaises(ValueError):
                net.endpoint(bad, 6)
        for j in (5, 7, 12, 20, 13.0):
            with self.assertRaises(ValueError):
                net.endpoint(h, j)
        net.c["layer_types"][6] = "linear_attention"
        with self.assertRaises(ValueError):
            net.endpoint(h, 6)
        with self.assertRaises(ValueError):
            net.capture(ids, loc)
        net.c["layer_types"][6] = "mlp"
        invalid = ids.clone()
        invalid[0, 0] = -1
        for tok, marks in (
            (ids[1:], loc),
            (ids, loc[:, :2]),
            (ids.float(), loc),
            (invalid, loc),
        ):
            with self.assertRaises(ValueError):
                net.capture(tok, marks)
            self.clean()
        for failure in (RuntimeError("failure"), lambda *args: net.early(ids, loc)):
            with (
                patch.object(net, "layer", side_effect=failure),
                self.assertRaises(RuntimeError),
            ):
                net.capture(ids, loc)
            self.clean()
        self.assertTrue(torch.equal(net.early(ids, loc), h))
