import math
import unittest

import rtm_repair_memodaydory_squid as s
import torch

o = s.o


class Paid:
    def __init__(self):
        self.a = self.b = None

    def ask(self, a):
        if self.a is not None:
            raise AssertionError("more than one first action")
        self.a = a.clone()
        return -a

    def finish(self, a, b):
        if self.b is not None or not torch.equal(a, self.a):
            raise AssertionError("duplicate or unselected")
        self.b = b.clone()
        return a * b


class Geometry(unittest.TestCase):
    def test_seed_plan(self):
        table = s.audit_seeds(s.MASTERS)
        self.assertEqual(len({x for row in table for x in row.values()}), 32)
        with self.assertRaises(ValueError):
            s.audit_seeds((2104001, 2104004))
        with self.assertRaises(ValueError):
            s.audit_seeds((2104997,))

    def test_byte(self):
        codes = torch.arange(256)
        signs = 2 * ((codes[:, None] >> torch.arange(8)) & 1) - 1
        byte = s.pack(signs.reshape(-1, 2, 4))
        self.assertEqual(byte.dtype, torch.uint8)
        self.assertTrue(torch.equal(byte.long(), codes))
        for bit in range(8):
            self.assertTrue(
                torch.equal(s.unpack(byte, bit // 4, bit % 4), signs[:, bit])
            )

    def test_maximum_minimum(self):
        normals = torch.tensor([0.0, 0.0, 1.0], dtype=o.DT).expand(1, 4, 3)
        future = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            dtype=o.DT,
        ).expand(1, 2, 4, 3)
        base = s.directions(normals, future, False)
        best = s.directions(normals, future, True)
        self.assertEqual(base.margin.max().item(), 0.0)
        self.assertAlmostEqual(best.margin.min().item(), 1 / math.sqrt(2))
        self.assertLess((best.axis * normals[:, 1:3]).sum(-1).abs().max().item(), 1e-12)
        self.assertAlmostEqual(best.axis.norm(dim=2).min().item(), 1.0)
        for h in range(2):
            for word in range(4):
                self.assertGreater(
                    (best.axis[0, h] @ future[0, h, word]).item()
                    * int(s.unpack(best.signs, h, word).item()),
                    0,
                )

    def test_rule(self):
        # Uniform designs within each logged action pair remove all spurious terms.
        x, w, a, z, b = torch.cartesian_prod(*([torch.tensor([-1, 1])] * 5)).T
        target = torch.where(z < 0, -x, w)
        reward = b * target
        c = -a * reward
        r = torch.stack([x, w, c], dim=1)
        log = s.y.Log(r, a, z, b, reward)
        rule = s.estimate(log)
        self.assertEqual(rule.first, -1)
        self.assertEqual(rule.source.tolist(), [0, 1, 0, 1])
        self.assertEqual(rule.polarity.tolist(), [-1, 1, -1, 1])
        obs = s.direct(rule, r, Paid())
        self.assertTrue(torch.equal(obs.a, -c))
        self.assertTrue(torch.equal(obs.b, torch.where(obs.z < 0, -x, w)))

    def test_adjoint_and_physical_change(self):
        stack = o.t.make(379101)
        r = torch.tensor([[1, 1, -1], [-1, 1, -1], [1, -1, 1]])
        lo, _, _ = o.setup(stack, o.Inputs(torch.tensor([24, 25, 26]), None))
        words = stack.ctx.net.w["model.embed_tokens.weight"]
        net = stack.nets[0]
        lower = o.project(net, lo, words[o.decision_token(3)])
        tail = lower.cache.tail.clone()
        axes = s.future_axes(net, tail)
        self.assertTrue(torch.equal(tail, lower.cache.tail))
        for aligned in (True, False):
            geom = s.directions(lower.q, axes, aligned)
            delta = s.write(lower, r, 4, geom)
            changed, raw = s.read(lower, delta, False)
            _, protected = s.read(lower, s.write(lower, r, 4), False)
            torch.testing.assert_close(raw, protected, rtol=0, atol=1e-12)
            for j in range(4):
                current = words[12 + j].expand(3, -1)
                ref = o.project(net, lower.cache, current)
                path = o.project(net, changed, current)
                observed = (o.b.raw(path, path.cache) - o.b.raw(ref, ref.cache))[
                    :, 1:3, 0
                ]
                predicted = (delta[:, 1:3, :, 0] * axes[:, :, j]).sum(-1)
                torch.testing.assert_close(observed, predicted, rtol=0, atol=1e-12)

    def test_small_accounting(self):
        stack = o.t.make(379102)
        rule = s.Rule(-1, torch.tensor([1, 0, 1, 0]), torch.tensor([-1, 1, 1, -1]))
        r = torch.tensor([[1, 1, -1], [-1, 1, -1], [1, -1, 1], [1, 1, 1]])
        original = Paid()
        row = s.evaluate(stack, rule, r, original, 379103)
        self.assertIsNone(original.a)
        total = s.summarize([row, row])
        self.assertEqual(total["projection_rows"], 32)
        self.assertEqual(total["geometry"]["simple"]["sign_bytes"], 8)
        self.assertEqual(total["geometry"]["aligned"]["dot_products"], 8 * 8 * 64)
        for result in total["results"].values():
            self.assertTrue(result["expanded_ok"])
            self.assertEqual(result["first_only"]["changed"], 0)
            m = result["metrics"]
            self.assertEqual(
                m["hits"] - total["teacher"]["hits"], m["fixed"] - m["lost"]
            )
