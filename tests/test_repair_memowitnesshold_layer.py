"""Compare split relation routing to independent Reader and full-model calls."""

import unittest

import rtm_repair_memotransfercheck_run as transfer
import rtm_repair_memowitnesshold_layer as layer
import test_repair_memofixedmix_layer as fixture
import torch
from rtm_repair_memolearn_tail import Tail
from test_repair_memolearn_tail import Gemma4, Network, Qwen35


class WitnessTest(unittest.TestCase):
    def setUp(self):
        self.f = fixture.FixedMix()
        self.f.setUp()
        self.s = torch.tensor([-1, 0, 1, -1, 1], dtype=torch.int8)

    def measure(self, key, other, witness):
        f = self.f
        return layer.measure(f.tail, f.rec, f.models, key, other, f.trust, witness)

    def read(self, x):
        f = self.f
        args = (f.tail, f.rec, x, f.trust)
        rows = [transfer.r.read(f.models[p], p, *args) for p in transfer.PATHS]
        dropped = f.models["internal"](*args, drop=2)
        return torch.stack(
            [v[0] for v in rows] + [f.rec["logits"], dropped[0]], 1
        ), rows[0][1]

    def test_key_routes(self):
        f = self.f
        x = layer.blends(f.key, f.new, self.s)
        self.assertEqual(tuple(x.shape), (5, 3, 4, 3, 19))
        for row, sign in enumerate(self.s.tolist()):
            a, b = f.key[row], f.new[row]
            for j, w in enumerate((0.25, 0.5, 0.75)):
                m = (1 - w) * a + w * b
                picked = (m, b, a)[sign]
                opposite = (m, a, b)[sign]
                route = x[row, j]
                torch.testing.assert_close(route[0, :2], m[:2])
                torch.testing.assert_close(route[0, 2], picked[2])
                torch.testing.assert_close(route[1], m)
                torch.testing.assert_close(route[2], picked)
                torch.testing.assert_close(route[3, :2], m[:2])
                torch.testing.assert_close(route[3, 2], opposite[2])

    def test_endpoints_steps_and_live(self):
        f = self.f
        for block in (Qwen35(), Gemma4(3)):
            f.tail = Tail(Network(block), [3, 7])
            f.rec = f.tail.collect(f.ids)
            contents = {k: v.clone() for k, v in f.rec.items()}
            x = layer.blends(f.key, f.new, self.s)
            got = self.measure(f.key, f.new, self.s)
            self.assertEqual(
                {k: tuple(v.shape) for k, v in got.items()},
                {
                    "endpoint": (5, 2, 9, 2),
                    "step": (5, 3, 9, 2),
                    "other": (5, 3, 3, 2),
                    "delta": (5, 3, 5),
                },
            )
            for j, v in enumerate((f.key, f.new)):
                torch.testing.assert_close(got["endpoint"][:, j], self.read(v)[0])
            for j in range(3):
                y, d = self.read(x[:, j, 0])
                torch.testing.assert_close(got["step"][:, j], y)
                torch.testing.assert_close(got["delta"][:, j], d, atol=1e-8, rtol=1e-6)
                live, _ = f.tail.live(f.ids, got["delta"][:, j])
                torch.testing.assert_close(live, y[:, 0])
                for k in range(3):
                    z = f.models["internal"](f.tail, f.rec, x[:, j, k + 1], f.trust)[0]
                    torch.testing.assert_close(got["other"][:, j, k], z)
            for k, v in f.rec.items():
                torch.testing.assert_close(v, contents[k], rtol=0, atol=0)

    def test_swap_ties_and_joint_removal(self):
        f = self.f
        a = self.measure(f.key, f.new, self.s)
        b = self.measure(f.new, f.key, -self.s)
        for k in a:
            torch.testing.assert_close(a[k], b[k].flip(1))
        c = self.measure(f.key, f.new, -self.s)
        torch.testing.assert_close(a["step"][:, :, 8], c["step"][:, :, 8])
        torch.testing.assert_close(a["step"][:, :, 0], c["other"][:, :, 2])
        torch.testing.assert_close(a["step"][1, :, 0, None], a["other"][1, :, 0:1])
        d = self.measure(f.key, f.key, self.s.float())
        torch.testing.assert_close(d["step"], d["endpoint"][:, :1].expand_as(d["step"]))

    def test_bad_witness(self):
        f = self.f
        for s in (
            self.s[:, None],
            self.s[1:],
            self.s * 2,
            self.s.bool(),
            self.s.double(),
            torch.full((5,), torch.nan),
        ):
            with self.assertRaises(ValueError):
                layer.blends(f.key, f.new, s)
