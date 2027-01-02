"""Test the shared implementation separately from any registered trial data."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_head_toy as t


@unittest.skipIf(torch is None, "requires torch")
class HeadRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def test_routes(self):
        for dtype, eps in [(torch.float32, 2e-5), (torch.float64, 1e-12)]:
            data = t.trial(dtype, 4122)
            for k, x in data.items():
                for v in x[1:]:
                    torch.testing.assert_close(
                        torch.from_numpy(v),
                        torch.from_numpy(x[0]),
                        atol=eps,
                        rtol=eps,
                        msg=k,
                    )

    def test_last_only_and_fallback(self):
        cfg, w, ids, loc, heads = t.fixture(torch.float64, 6332)
        self.assertEqual((len(t.KIND), t.KIND[42], t.KIND[-2:]), (52, "f", "lm"))

        class Trace(t.Endpoint):
            def linear(self, name, x):
                if name in (
                    "model.layers.50.mixer.z_proj",
                    "model.layers.50.mixer.out_proj",
                    "model.layers.51.mixer.up_proj",
                    "model.layers.51.mixer.down_proj",
                ):
                    self.projected.append(tuple(x.shape))
                return super().linear(name, x)

            def _read_last(self, x, cond):
                self.used = True
                return super()._read_last(x, cond)

        net = Trace(cfg, w, chunk=2)
        reference = t.Writer(cfg, w, chunk=2)
        for j in range(len(t.ARMS)):
            net.used = False
            net.projected = []
            row = t.route(net, ids, loc, j, heads, t.RECORDS, {})
            kept = 8 - int((row["strong"] | row["sent"]).sum())
            self.assertEqual(net.used, kept > 0)
            self.assertEqual([v[0] for v in net.projected], [kept] * 4 if kept else [])
            self.assertFalse(net._active)
        net.used = False
        net.projected = []
        with torch.no_grad():

            def whole(reader):
                return reader.finish(reader.encode(reader.prepare(ids, loc)), 1)

            torch.testing.assert_close(
                whole(net), whole(reference), atol=1e-12, rtol=1e-12
            )
        self.assertFalse(net.used)

    def test_selected_rows(self):
        cfg, w, ids, loc, heads = t.fixture(torch.float32, 5884)
        for keep in ([], [1], [1, 4, 5, 6, 7], list(range(8))):
            mask = torch.tensor([i in keep for i in range(8)])

            def run(cls, mask=mask):
                net = cls(cfg, w)
                return net.suffix(ids, loc, heads[0], "learned", lambda _: mask)

            torch.testing.assert_close(
                run(t.Endpoint), run(t.Writer), atol=2e-5, rtol=2e-5
            )

    def test_terminal_failure_cleanup(self):
        cfg, w, ids, loc, heads = t.fixture(torch.float32, 5888)
        net = t.Endpoint(cfg, w)
        with (
            patch.object(net, "_terminal_mlp", side_effect=RuntimeError("stop")),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            net.write(ids, loc, *heads, "learned")
        self.assertFalse(net._active)
        self.assertIsNone(net._writer_request)
        self.assertIsNone(net._marks)
        actual = net.write(ids, loc, *heads, "learned")
        expected = t.Writer(cfg, w).write(ids, loc, *heads, "learned")
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
