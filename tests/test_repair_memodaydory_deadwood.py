import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_deadwood as d
import torch


class DeadwoodTests(unittest.TestCase):
    def test_order(self):
        jobs = list(d.schedule())
        self.assertEqual(len(set(jobs)), 54)
        self.assertEqual([s for _, s, _ in jobs[::18]], list(d.SCOPES))

    def test_unary_projection(self):
        torch.set_num_threads(1)
        x = torch.arange(8 * 20 * 8, dtype=torch.float64).reshape(8, 20, 8).cos()
        theta = torch.arange(113, dtype=x.dtype).sin()
        paths = d.law.g._paths()
        role = torch.arange(8) % 2
        one = d.single(x, role, {"theta": theta}, paths)
        both = d.law.g._read(x[:, :-1], theta.expand(8, -1), paths)
        torch.testing.assert_close(
            one, 2 * both.logits[torch.arange(8), role].sigmoid() - 1
        )

    def test_full_amendment(self):
        torch.set_num_threads(1)
        n = 16
        x = torch.arange(n * 20 * 8, dtype=torch.float64).reshape(n, 20, 8).sin()
        tools = torch.arange(8).repeat_interleave(2)
        v = SimpleNamespace(
            x=x,
            tools=tools,
            forced=torch.tensor([[-1.0, 1.0]], dtype=x.dtype).expand(n, 2),
        )
        c = {
            "theta": torch.arange(113, dtype=x.dtype).cos(),
            "table": x.new_ones(2, 4, 4),
        }
        for tag in d.fit.HEADS:
            c[tag] = d.sp.prior() + 0.03
        c["signed"] = x.new_tensor([0.05, 0.4, 0.3, 0.1, 0.5])
        c["interaction"] = x.new_ones(101)
        for tag in (*d.fit.HEADS, *d.fit.RIDGES):
            c[tag + "Alpha"] = x.new_tensor([0.5, 0.0, 1.0, 0.25])
        net = d.fit.network(774)
        h = torch.zeros(8, 4, 2, dtype=torch.bool)
        old = d.fit.source(774, 0)
        changed = d.fit.source(774, 0, change=(False, True))
        data = {
            "x": x,
            "tools": tools,
            "history": h,
            **d.b.pairs(old),
            "revision": d.b.pairs(changed)["events"][:, 1:, 3:],
        }
        ref = d.reference(net, c, v, h, old, changed)
        for scope in d.SCOPES:
            for mode in d.MODES:
                pred, r = d.verify_batch(
                    net, c, d.law.g._paths(), data, scope, mode, ref
                )
                self.assertLess(r["maxError"], 1e-9)
                if scope == "cycle":
                    self.assertTrue(torch.equal(pred[:2], pred[2:]))
                    self.assertEqual(
                        r["rereadOriginal"],
                        0 if mode in ("full", "compact") else n // 2,
                    )
                    self.assertEqual(r["finalBytes"], 2 * (8 * 4 * 8 + n))
