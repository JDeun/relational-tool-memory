"""Synthetic checks for a second compact selection after layer 46."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_cascade_rows import narrow
    from rtm_repair_memodaydory_suffix_model import Suffix
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


MAPS = (
    "_ids",
    "_marks",
    "gather",
    "expand",
    "_restore",
    "_pad",
    "_shared",
    "prefix",
    "_snapshot",
)


def mask(rows):
    keep = torch.zeros(8, dtype=torch.bool)
    keep[rows] = True
    return keep


def prepare(net, ids, loc, rows):
    net.prepare(ids, loc)
    net._active = True
    net._recall_trace = (torch.arange(64).view(8, 8).float(),) * 2 + (
        torch.arange(4).float(),
    ) * 2
    return net._retain(lambda _: mask(rows))


@unittest.skipIf(torch is None, "requires torch")
class CascadeRows(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def test_second_map_equals_single_selection_for_every_subset(self):
        _, net, _ = readers(torch.float32)
        direct = Suffix(net.c, net.w)
        # Endpoints 3 and 4 can become adjacent identical singletons from
        # different original pairs. They must retain disjoint projections.
        self.ids[4] = self.ids[3]
        self.loc[4] = self.loc[3]
        for first in (list(range(8)), [1, 2, 3, 4, 5, 7], [1, 3, 4, 7], [5]):
            for code in range(1, 1 << len(first)):
                indices = torch.tensor(
                    [i for i in range(len(first)) if code & (1 << i)]
                )
                initial = prepare(net, self.ids, self.loc, first)
                final = initial[indices].tolist()
                prepare(direct, self.ids, self.loc, final)
                trace = net._recall_trace
                before = tuple(t.clone() for t in trace)
                self.assertIsNone(narrow(net, indices))
                self.assertIs(net._recall_trace, trace)
                torch.testing.assert_close(trace, before, atol=0, rtol=0)
                for name in (*MAPS, "n_trimmed", "n_valid", "n_unique", "n_full"):
                    torch.testing.assert_close(
                        getattr(net, name), getattr(direct, name), atol=0, rtol=0
                    )
                if final == [3, 4]:
                    self.assertEqual(net.n_valid, net.n_unique)

    def test_actual_tail_matches_selecting_final_rows_at_42(self):
        for dtype, atol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            _, net, w = readers(dtype)
            for mode in ("base", "learned", "direct"):
                args = self.ids, self.loc, None if mode == "base" else w, mode
                for first, local in (
                    ([0, 1, 2, 3, 5, 7], [1, 3, 4]),
                    ([1, 2, 3, 4, 5, 7], [0, 1, 2, 4]),
                    ([2, 3, 4], [1]),
                ):
                    final = [first[i] for i in local]
                    rows, expected = net.suffix(
                        *args, lambda _, final=final: mask(final)
                    )
                    layer = net.layer
                    seen = []

                    def step(
                        x, j, cond=None, layer=layer, net=net, seen=seen, local=local
                    ):
                        out = layer(x, j, cond)
                        seen.append(len(out))
                        if j != 46:
                            return out
                        indices = torch.tensor(local)
                        trace = net._recall_trace
                        narrow(net, indices)
                        self.assertIs(trace, net._recall_trace)
                        return out.index_select(0, indices)

                    with patch.object(net, "layer", step):
                        initial, actual = net.suffix(
                            *args, lambda _, first=first: mask(first)
                        )
                    # The test owns the global index list, just like a caller.
                    self.assertTrue(torch.equal(initial[local], rows))
                    self.assertEqual(
                        seen, [8] * 43 + [len(first)] * 4 + [len(local)] * 5
                    )
                    torch.testing.assert_close(actual, expected, rtol=atol, atol=atol)
                    self.assertFalse(net._active)
                    self.assertIsNone(net._recall_trace)

    def test_noop_empty_and_invalid_local_indices(self):
        _, net, _ = readers(torch.float32)
        with self.assertRaises(ValueError):
            narrow(net, torch.arange(8))
        for first in (list(range(8)), [1, 3, 5, 7]):
            prepare(net, self.ids, self.loc, first)
            valid = torch.arange(len(first))
            trace = net._recall_trace
            maps = [getattr(net, name) for name in MAPS]
            counts = net.n_trimmed, net.n_valid, net.n_unique
            for invalid in (
                valid.tolist(),
                valid.int(),
                valid.bool(),
                valid.to("meta"),
                valid.to_sparse(),
                valid[:, None],
                valid[0],
                valid.flip(0),
                valid - 1,
                torch.tensor([0, 0]),
                torch.tensor([len(first)]),
            ):
                with self.assertRaises(ValueError):
                    narrow(net, invalid)
            self.assertIsNone(narrow(net, valid))
            self.assertEqual((net.n_trimmed, net.n_valid, net.n_unique), counts)
            for name, old in zip(MAPS, maps, strict=True):
                self.assertIs(getattr(net, name), old)
            self.assertIsNone(narrow(net, valid[:0]))
            self.assertEqual((net.n_trimmed, net.n_valid, net.n_unique), (0, 0, 0))
            self.assertIs(net._recall_trace, trace)
