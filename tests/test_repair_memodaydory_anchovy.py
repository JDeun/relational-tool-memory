import unittest

import rtm_repair_memodaydory_anchovy as a
import torch


class EarlyRead(unittest.TestCase):
    def test_range(self):
        self.assertEqual(len(a.audit([2108001])[0]), 5)
        with self.assertRaises(ValueError):
            a.audit([2108001, 2108004])

    def test_geometry_and_recovery(self):
        stack = a.o.t.make(3830001)
        r = a.y.VALUES[:8, :3]
        prefix = torch.arange(8) % 4 + 24
        lo, *upper = a.o.setup(stack, a.o.Inputs(prefix, None))
        x = stack.ctx.net.w["model.embed_tokens.weight"][a.o.decision_token(8)]
        step = a.o.project(stack.nets[0], lo, x)
        delta = a.write(step, r)
        self.assertTrue(((delta[:, 1:3].norm(dim=2) > 0).sum(-1) <= 1).all())
        first = a.s.advance(stack, upper, x, step, delta, False)
        torch.testing.assert_close(first.logit[:, 0, 0], r[:, 2].to(a.DT))
        torch.testing.assert_close(
            first.logit[:, 1:3], a.o.b.raw(step, step.cache)[:, 1:3], atol=1e-12, rtol=0
        )
        lengths = first.next.caches[0].state[:, 1:3].norm(dim=2)
        self.assertTrue(
            ((lengths[:, :, 1] - lengths[:, :, 0]) * r[:, :2] >= 1 - 1e-10).all()
        )
        rule = a.s.Rule(1, torch.tensor([0, 1, 0, 1]), torch.tensor([-1, 1, 1, -1]))
        for z in (-1, 1):
            b = a.read(first.next, rule, r[:, 2], torch.full_like(r[:, 2], z))
            want = r[:, 2] * r[:, 0] if z == -1 else -r[:, 2] * r[:, 1]
            self.assertTrue(torch.equal(b, want))

    def test_already_large(self):
        q = torch.tensor([[[1.0, 0, 0]]]).expand(2, 4, 3).to(a.DT)
        m = torch.zeros(2, 4, 3, 2, dtype=a.DT)
        m[:, 1:3, 2, 1] = 4
        step = a.o.Terms(a.o.g.cache.Cache(None, m), q, None, None, None, None)
        self.assertFalse(
            a.write(step, torch.ones(2, 3, dtype=torch.long))[:, 1:3].count_nonzero()
        )

    def test_known_feedback_law(self):
        rule = a.s.Rule(1, torch.tensor([0, 1, 0, 1]), torch.tensor([1, 1, 1, 1]))
        r = torch.ones(2, 3, dtype=torch.long)
        action = r[:, 0]
        receipt = a.o.Observation(action, action, action, torch.tensor([1, -1]))
        p = a.update(rule, torch.full((2,), 0.5, dtype=a.DT), r, receipt)
        torch.testing.assert_close(
            p, torch.tensor([0.125 + 0.75 * 29 / 38, 0.125 + 0.75 * 3 / 26], dtype=a.DT)
        )
        self.assertEqual(a.wants(torch.tensor([0.5, 0.875])).tolist(), [True, False])

    def test_counter(self):
        ref = torch.ones(3, 2, 5, dtype=torch.long)
        x = ref.clone()
        x[0, 0, 0] = 0
        x[1, 1, 1] = -1
        x[2, 1, 3] = -1
        report = a.compare({"before": ref, "other": x})["other"]
        self.assertEqual(report["choices_different"], 2)
        self.assertEqual(report["streams_with_different_choices"], 1)
        self.assertEqual(report["event_diff"], 3)


if __name__ == "__main__":
    unittest.main()
