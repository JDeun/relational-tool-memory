"""Hand checks of separate calibration, zero-use and retrieval."""

import unittest

import rtm_repair_memodaydory_trysail as t
import torch
from test_repair_memodaydory_gunport_read import small


class Trysail(unittest.TestCase):
    def test_shrink(self):
        a = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
        z = torch.tensor([1.0, -1.0, 0.0], dtype=a.dtype)
        self.assertAlmostEqual(float(t.slope(a, z, z)), 2 / 3)
        self.assertEqual(float(t.slope(a, z, -z)), 0)
        self.assertEqual(float(t.slope(a, z, 2 * z)), 1)
        self.assertEqual(float(t.slope(a[:0], z[:0], z[:0])), 0)

    def test_groups(self):
        patterns = torch.tensor([[[-1, 1, -1, 1], [-1, 1, 1, -1]]])
        self.assertEqual(
            t.group(torch.tensor([[0.25, -0.5]]), patterns).tolist(), [[1, 2]]
        )
        self.assertEqual(
            t.group(torch.tensor([[0.5, -0.25]]), patterns).tolist(), [[0, 3]]
        )

    def test_active_rows(self):
        net, v, _, est, b = small()
        w = t.sp.prior() + 0.06 * torch.sin(torch.arange(49, dtype=v.x.dtype))
        prefix = t.r.prepare(net, v)
        q = t.sp.adapted(net, prefix, est.joint, b.pair.table, w)
        s = t.base(q)
        for a in (
            torch.zeros_like(s),
            torch.ones_like(s),
            torch.arange(16, dtype=s.dtype).reshape_as(s) % 2,
        ):
            got = t.selected(net, prefix, est.joint, q.table, w, s, a)
            torch.testing.assert_close(got, t.mix(s, t.sp.read(q, w), a))
            self.assertTrue(torch.equal(got[a == 0], s[a == 0]))

    def test_replay(self):
        net, v, empty, est, b = small()
        y = torch.tensor(
            [[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=v.x.dtype
        ).repeat(2, 1)
        standard = t.rd.heads([b], y)
        w = t.sp.prior() + 0.05 * torch.cos(torch.arange(49, dtype=v.x.dtype))
        weights = standard, dict.fromkeys(t.sp.KINDS, w)
        gates = t.calibration(
            net, {"case": v_with_y(v, y)}, empty, {"case": est}, weights
        )
        *_, a, z, moves = t.run(net, v, empty, est, weights, gates)
        self.assertEqual(len(moves), 16)
        self.assertLess(max(a[2], z[2]), 1e-9)


def v_with_y(v, y):
    from types import SimpleNamespace

    return SimpleNamespace(**vars(v), forced=y)
