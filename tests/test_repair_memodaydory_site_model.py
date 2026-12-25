"""Position-independent write tests with a toy single-repeat Dory."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_site_model import Sites


@unittest.skipIf(torch is None, "requires torch")
class TestSites(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        cfg, weights, self.ids, self.loc, _ = fixture(torch.float32, 76031)
        self.model = Sites(cfg, weights)

    def test_all_sites_and_mutating_reader_are_passive(self):
        layers = tuple(range(52))
        seen = []

        def reader(j, h):
            seen.append(j)
            self.assertFalse(h.requires_grad)
            h.fill_(float("nan"))

        model = self.model
        ref = PackedLast(model.c, model.w)
        margin, h42, *_ = ref.recall(self.ids, self.loc, None, "base")
        got, trace = model.sites(self.ids, self.loc, layers, reader)
        self.assertEqual(seen, list(layers))
        self.assertEqual(tuple(trace), layers)
        self.assertTrue(
            all(h.shape == (8, 8) and torch.isfinite(h).all() for h in trace.values())
        )
        self.assertTrue(torch.equal(got, margin))
        self.assertTrue(torch.equal(trace[42], h42))
        unchanged, empty = model.sites(self.ids, self.loc, [])
        self.assertEqual(empty, {})
        self.assertTrue(torch.equal(unchanged, margin))

    @torch.no_grad()
    def test_nonzero_writes_match_independent_dense_forward(self):
        cfg, weights, ids, loc, heads = fixture(torch.float64, 76032)
        model = Sites(cfg, weights)
        layers = (0, 13, 14, 37, 38, 42, 50, 51)
        pos = core.positions(loc)
        template = torch.zeros(8, 8, dtype=torch.float64)
        template[0] = heads[2] * 0.025
        captured = {}

        class Reference(Dory):
            def layer(self, x, j, cond=None):
                out = super().layer(x, j, cond)
                if j in layers:
                    captured[j] = out[pos[:2]]
                    out[pos[:2]] += template
                return out

        ref = Reference(cfg, weights)
        expected = core.margin(ref, ref.finish(ref.encode(ids), 1), pos)
        before, _ = model.sites(ids, loc, layers)

        def write(j, h):
            return template

        got, trace = model.sites(ids, loc, layers, write)
        self.assertTrue(torch.equal(got[1:], before[1:]))
        self.assertNotEqual(float(got[0]), float(before[0]))
        torch.testing.assert_close(got, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(trace, captured, atol=1e-12, rtol=1e-12)
        restored, _ = model.sites(ids, loc, layers, lambda j, h: torch.zeros_like(h))
        self.assertTrue(torch.equal(restored, before))
        repeated, _ = model.sites(ids, loc, layers, write)
        self.assertTrue(torch.equal(repeated, got))

    def test_validate_inputs_and_updates(self):
        for layers in (None, [51, 1], [2, 2], [False], [-1], [52], [1.0]):
            with self.assertRaises(ValueError):
                self.model.sites(self.ids, self.loc, layers)
        for write in (
            False,
            lambda j, h: h.double(),
            lambda j, h: h[0],
            lambda j, h: h.to_sparse(),
            lambda j, h: h.to("meta"),
            lambda j, h: h.fill_(float("inf")),
        ):
            with self.assertRaises(ValueError):
                self.model.sites(self.ids, self.loc, [1], write)
            self.assert_clean()

    def assert_clean(self):
        self.assertFalse(self.model._active)
        for name in ("_site_request", "_recall_request", "_recall_trace", "_marks"):
            self.assertIsNone(getattr(self.model, name))

    def test_exception_and_reentry_do_not_leak_hooks(self):
        def reenter(j, h):
            self.model.sites(self.ids, self.loc, [4])

        for j in (1, 28, 50):
            with self.assertRaisesRegex(RuntimeError, "Overlapping"):
                self.model.sites(self.ids, self.loc, [j], reenter)
            self.assert_clean()
        result = self.model.sites(self.ids, self.loc, [1])[0]
        self.assertTrue(
            torch.equal(result, self.model.recall(self.ids, self.loc, None, "base")[0])
        )
