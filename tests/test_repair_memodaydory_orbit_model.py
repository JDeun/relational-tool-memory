"""Compare each eight-row MLP fork with a separate all-token synthetic pass."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_orbit_model import Orbit
    from rtm_repair_memodaydory_site_model import Sites


@unittest.skipIf(torch is None, "requires torch")
class OrbitTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        cfg, w, self.ids, self.loc, _ = fixture(torch.float32, 988764)
        self.net = Orbit(cfg, w, chunk=2)
        self.ref = Sites(cfg, w, chunk=2)

    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, torch.float32)
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )

    def clean(self):
        self.assertFalse(self.net._active)
        for key in (
            "_orbit_request",
            "_recall_request",
            "_recall_trace",
            "_marks",
            "_encoded",
            "_ids",
            "gather",
            "expand",
        ):
            self.assertIsNone(getattr(self.net, key), key)

    def test_prefix_and_counterfactuals(self):
        ids, loc = self.ids, self.loc
        base, trace = self.ref.sites(ids, loc, (16, 17, 20, 22, 25, 27, 31, 42))
        with patch.object(self.net, "layer", wraps=self.net.layer) as visits:
            prior = self.net.prior16(ids, loc)
            self.assertEqual(
                [c.args[1] for c in visits.call_args_list], list(range(17))
            )
        self.same(prior, trace[16])
        self.clean()
        step = 0.125 * prior.roll(1, dims=1).tanh()
        shifts = {
            "positive": step,
            "reverse": -step,
            "erase": torch.zeros_like(step),
            "reapply": step,
            "single": step / 3,
            "corrected": step.roll(1, dims=0),
            "linear": step * 0.5,
        }
        old = 0.2 * trace[42].tanh()
        calls = []

        def write(h):
            calls.append(16)
            self.same(h, prior)
            h.fill_(float("nan"))
            return shifts

        def legacy(h):
            calls.append(42)
            self.same(h, trace[42])
            h.zero_()
            return old

        with patch.object(self.net, "_inputs_at", wraps=self.net._inputs_at) as inputs:
            result = self.net.audit(ids, loc, write, legacy)
        self.assertEqual(
            [tuple(c.args[1].shape) for c in inputs.call_args_list if c.args[0] == 17],
            [(8, 8)] * 7,
        )
        self.assertEqual(calls, [16, 42])
        self.clean()
        for j, h in trace.items():
            self.same(result[f"h{j}"], h)
        self.same(result["delta"], step)
        self.same(result["legacyDelta"], old)
        self.same(result["margin"], base)
        self.same(result["zeroMargin"], base)
        self.same(result["reapply"], result["positive"])
        self.assertFalse(torch.equal(result["positive"], result["reverse"]))
        _, full = self.ref.sites(ids, loc, (16, 17, 42))
        self.same(full[17], result["h17"])
        for name, delta in shifts.items():
            _, ref = self.ref.sites(
                ids, loc, (16, 17), lambda j, h, delta=delta: delta if j == 16 else None
            )
            torch.testing.assert_close(result[name], ref[17], rtol=2e-5, atol=2e-5)
        expected, _ = self.ref.sites(ids, loc, (42,), lambda j, h: old)
        self.same(result["legacyMargin"], expected)

    def test_reentry_and_cleanup(self):
        ids, loc = self.ids, self.loc
        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            self.net.audit(
                ids, loc, lambda h: self.net.prior16(ids, loc), torch.zeros_like
            )
        self.clean()
        with self.assertRaises(ValueError):
            self.net.audit(ids, loc, lambda h: {}, torch.zeros_like)
        self.clean()
        ref = self.ref.sites(ids, loc, (16,))[1][16]
        self.same(self.net.prior16(ids, loc), ref)
        self.clean()
