"""Toy equivalence checks for selecting rows between Dory layers 42 and 43."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_recall_model as recall
    from rtm_repair_memodaydory_suffix_model import Suffix
    from test_repair_memodaydory_holdback_model import model
    from test_repair_memodaydory_isolate_model import batch


def readers(dtype, end=6):
    small, _, _ = model(dtype)
    cfg, weights = small.c, small.w
    cfg["n_recurrent_layers"] = end - cfg["n_input_layers"]
    cfg["n_output_layers"] = 52 - end
    # Exercise GDP in the reduced batch as well as attention and MLP.
    cfg["layer_types"][46] = cfg["layer_types"][6]
    for name, value in list(weights.items()):
        if name.startswith("model.layers.6."):
            weights[name.replace("layers.6.", "layers.46.")] = value
    w = torch.linspace(-0.1, 0.1, 18, dtype=dtype)
    w[-1] = 0.75
    return recall.Recall(cfg, weights), Suffix(cfg, weights), w


def selections():
    yield [-1] * 4, list(range(8))
    yield [1, -1, 1, 0], [1, 2, 3, 5, 6]
    yield [0, 1, 0, 1], [0, 3, 4, 7]
    # Include an isolated second row, an intact pair, unrelated singletons
    # and every possible number of surviving rows.
    for indices in (
        [],
        [5],
        [0, 1],
        [1, 6],
        [1, 4, 5],
        [1, 2, 3, 6],
        [0, 1, 3, 5, 7],
        [0, 1, 4, 5, 6, 7],
        [0, 1, 2, 3, 5, 6, 7],
        list(range(8)),
    ):
        yield [i in indices for i in range(8)], indices


@unittest.skipIf(torch is None, "requires torch")
class SuffixRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def cleared(self, net):
        self.assertFalse(net._active)
        for name in (
            "_encoded",
            "_ids",
            "_marks",
            "_snapshot",
            "_restore",
            "_pad",
            "_shared",
            "gather",
            "expand",
            "prefix",
            "_recall_request",
            "_recall_trace",
        ):
            self.assertIsNone(getattr(net, name), name)

    def test_unadjusted_margins_and_pre_edit_callback(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            for end in (6, 48):
                old, net, w = readers(dtype, end)
                for mode in ("base", "direct", "learned"):
                    args = self.ids, self.loc, None if mode == "base" else w, mode
                    final, h, delta, raw, gate, expected = old.recall(*args)
                    if mode == "learned":
                        self.assertTrue(delta.any())
                    if mode == "direct":
                        self.assertFalse(torch.equal(final, expected))
                    for choices, indices in selections():
                        seen = []

                        def choose(hidden, seen=seen, net=net, choices=choices):
                            seen.append((hidden, *net._recall_trace[2:]))
                            return torch.tensor(choices)

                        with (
                            self.subTest(dtype=dtype, end=end, mode=mode, rows=indices),
                            patch.object(net, "finish", side_effect=AssertionError),
                            patch.object(net, "recall", side_effect=AssertionError),
                            patch.object(recall, "_adjust", side_effect=AssertionError),
                        ):
                            keep, scores = net.suffix(*args, choose)
                            torch.testing.assert_close(
                                seen, [(h, raw, gate)], rtol=0, atol=0
                            )
                            torch.testing.assert_close(
                                keep, torch.tensor(indices, dtype=torch.long)
                            )
                            eps = 0 if len(indices) == 8 else tol
                            torch.testing.assert_close(
                                scores, expected[indices], rtol=eps, atol=eps
                            )
                            self.cleared(net)

    def test_all_exit_skips_tail_and_unneeded_recurrent_update(self):
        for end in (6, 42, 43, 48):
            old, net, w = readers(torch.float64, end)
            args = self.ids, self.loc, w, "learned"
            with (
                self.subTest(end=end),
                patch.object(net, "layer", wraps=net.layer) as layer,
                patch.object(net, "linear", wraps=net.linear) as linear,
                patch.object(core, "margin", side_effect=AssertionError),
            ):
                keep, scores = net.suffix(
                    *args, lambda h: torch.zeros(8, dtype=torch.bool)
                )
                self.assertEqual(keep.shape, (0,))
                self.assertEqual(scores.shape, (0,))
                self.assertEqual(keep.dtype, torch.long)
                self.assertEqual(scores.dtype, w.dtype)
                self.assertEqual(
                    [c.args[1] for c in layer.call_args_list], list(range(43))
                )
                names = [c.args[0] for c in linear.call_args_list]
                for op in ("model.state_update.proj", "model.loop_seam.exit_gate"):
                    self.assertEqual(names.count(op), int(end <= 42))
                self.assertEqual((net.n_trimmed, net.n_valid, net.n_unique), (0, 0, 0))
                self.cleared(net)
            # Immediately reuse the same instance for a single surviving row.
            keep, scores = net.suffix(*args, lambda h: torch.arange(8) == 7)
            self.assertEqual(keep.tolist(), [7])
            torch.testing.assert_close(
                scores, old.recall(*args)[-1][keep], rtol=1e-12, atol=1e-12
            )
            self.cleared(net)

    def test_layer_rows_width_and_original_prefix_identity(self):
        old, net, w = readers(torch.float32)
        width = int(self.loc[:, 0].max()) + 1
        # Two singletons look identical, but belong to different pairs.
        self.ids[6] = self.ids[5]
        self.loc[6] = self.loc[5]
        selected = [0, 2, 3, 5, 6]
        self.assertLess(int(self.loc[selected, 0].max()) + 1, width)
        args = self.ids, self.loc, w, "learned"
        expected = old.recall(*args)[-1]
        visits = []
        maps = {}
        layer = net.layer

        def log(x, j, cond=None):
            visits.append((j, x.shape[0], x.shape[1]))
            if j in (42, 43):
                maps[j] = net.expand.clone(), net.gather.clone(), net.n_unique
            return layer(x, j, cond)

        with patch.object(net, "layer", log):
            keep, scores = net.suffix(*args, lambda h: torch.tensor([0, -1, 1, 0]))
        self.assertEqual(keep.tolist(), selected)
        torch.testing.assert_close(scores, expected[keep], rtol=2e-5, atol=2e-5)
        self.assertEqual(visits, [(j, 8 if j <= 42 else 5, width) for j in range(52)])
        before, _, original_count = maps[42]
        after, gather, count = maps[43]
        original = before[keep]
        valid = original != original_count
        self.assertTrue(torch.equal(valid, after != count))
        # Every retained valid position has exactly its old sharing class.
        a, b = original[valid], after[valid]
        self.assertTrue(torch.equal(a[:, None] == a, b[:, None] == b))
        self.assertLess(count, int(valid.sum()))
        self.assertTrue(torch.equal(after.flatten()[gather], torch.arange(count)))
        self.cleared(net)

    def test_bad_choices_and_inputs(self):
        _, net, w = readers(torch.float32)
        args = self.ids, self.loc, w, "learned"
        good = torch.tensor([-1, 0, 1, 1])
        for choice in (
            good.tolist(),
            good.float(),
            good.int(),
            good.to_sparse(),
            good.to("meta"),
            good[:3],
            good[:, None],
            good + 1,
            good - 1,
            good.bool(),
            good.repeat(2),
            torch.ones((8, 1), dtype=torch.bool),
            torch.ones(8, dtype=torch.uint8),
            torch.ones(8, dtype=torch.bool).to_sparse(),
            torch.ones(8, dtype=torch.bool, device="meta"),
        ):
            with self.assertRaisesRegex(ValueError, "choices"):
                net.suffix(*args, lambda _, choice=choice: choice)
            self.cleared(net)
        bad = self.loc.clone()
        bad[2, 1] -= 1
        for invalid in (
            (self.ids, bad, w, "learned"),
            (self.ids[:6], self.loc[:6], w, "learned"),
            (self.ids, self.loc, w, "reverse"),
            (self.ids, self.loc, w, "base"),
            (self.ids, self.loc, w.double(), "learned"),
            (self.ids, self.loc, w * torch.nan, "direct"),
        ):
            with self.assertRaises(ValueError):
                net.suffix(*invalid, lambda _: good)
            self.cleared(net)

    def test_reentry_abort_and_retry(self):
        old, net, w = readers(torch.float64)
        args = self.ids, self.loc, w, "learned"
        expected = old.recall(*args)[-1]

        def choose(h):
            # Changes to the callback's copy cannot edit the continuation.
            h.fill_(torch.nan)
            return torch.arange(8) == 5

        def abort(h):
            raise RuntimeError("callback failed")

        with self.assertRaisesRegex(RuntimeError, "Reentrant"):
            net.suffix(*args, lambda _: net.suffix(*args, choose))
        self.cleared(net)
        with self.assertRaisesRegex(RuntimeError, "Reentrant"):
            net.suffix(*args, lambda _: net.recall(*args))
        self.cleared(net)
        with self.assertRaisesRegex(RuntimeError, "callback failed"):
            net.suffix(*args, abort)
        self.cleared(net)
        layer = net.layer

        def fail(x, j, cond=None):
            if j == 46:
                raise RuntimeError("suffix failed")
            return layer(x, j, cond)

        with (
            patch.object(net, "layer", fail),
            self.assertRaisesRegex(RuntimeError, "suffix failed"),
        ):
            net.suffix(*args, choose)
        self.cleared(net)
        keep, scores = net.suffix(*args, choose)
        torch.testing.assert_close(scores, expected[keep], rtol=1e-12, atol=1e-12)
        self.cleared(net)
