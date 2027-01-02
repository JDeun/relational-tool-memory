import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_haddock as h
import torch

o = h.o


class OneShot:
    """A second query of either kind fails, and the first action is binding."""

    def __init__(self):
        self.first = None
        self.last = None

    def ask(self, a):
        if self.first is not None:
            raise AssertionError("duplicate initial test")
        self.first = a.clone()
        return -a

    def finish(self, a, b):
        if self.last is not None or not torch.equal(a, self.first):
            raise AssertionError("out of order")
        self.last = b.clone()
        return a * b


class Readers(unittest.TestCase):
    def test_seeds(self):
        rows = h.audit_seeds(h.MASTERS)
        self.assertEqual(len({s for row in rows for s in row.values()}), 56)
        with self.assertRaises(ValueError):
            h.audit_seeds((2102001, 2102007))
        with self.assertRaises(ValueError):
            h.audit_seeds((2102994,))
        r = torch.zeros(12, 3)
        self.assertTrue(
            h.inputs(375101, r, 16).prefix.max() < h.inputs(375102, r, 24).prefix.min()
        )

    def test_joint_mean_and_head_parameters(self):
        fit = h.initialize(375103)
        self.assertEqual(sum(p.numel() for p in fit), 952)
        x = torch.arange(32, dtype=o.DT).reshape(4, 8) / 16
        route = torch.arange(4)
        all_heads = [
            torch.tanh(o.b.augmented(x) @ w) @ v
            for w, v in zip(fit.branches, fit.combine, strict=True)
        ]
        torch.testing.assert_close(h.read(fit, x, route), torch.stack(all_heads).diag())
        torch.testing.assert_close(h.read(fit, x, route, True), sum(all_heads) / 2)
        torch.testing.assert_close(h.read(fit, x, 3 - route, True), sum(all_heads) / 2)

    def test_route_gradient(self):
        fit = h.initialize(375104)
        fit.branches.requires_grad_()
        x = torch.ones(2, 8, dtype=o.DT)
        h.read(fit, x, torch.tensor([1, 3])).sum().backward()
        norm = fit.branches.grad.abs().sum((1, 2))
        self.assertEqual((norm > 0).tolist(), [False, True, False, True])

    def test_bits_only(self):
        for sign, expected in [(1, [-1, 1, -1, 1]), (-1, [-1, -1, 1, 1])]:
            env = OneShot()
            a = torch.full((4,), sign)
            path = h.commit(a, torch.arange(4), env)
            self.assertEqual(path.b.tolist(), expected)
            self.assertTrue(torch.equal(path.b, env.last))

    def test_fees_and_gain(self):
        a = torch.tensor([1, -1, 1])
        b = torch.tensor([1, 1, -1])
        path = o.Observation(a, -a, b, a)
        reference = o.Observation(-a, a, b, b)
        m = h.grade(path, reference, a, b)
        self.assertEqual((m["net32"], m["fixed"], m["lost"], m["both"]), (60, 1, 1, 3))
        self.assertEqual((m["changed_a"], m["changed_b"]), (3, 0))

    def test_selected_feedback_and_equivalence(self):
        stack = o.t.make(375105)
        fit = h.initialize(375106)
        r = torch.tensor([[1, -1, 1], [1, 1, -1], [-1, 1, 1], [-1, -1, -1]])
        x = h.inputs(375107, r, 24)
        cache = o.setup(stack, x)
        records = {}
        for mode in h.MODES:
            env = OneShot()
            path, records[mode] = h.neural(stack, fit, cache, x, env, mode)
            self.assertTrue(torch.equal(path.a, env.first))
            self.assertTrue(torch.equal(path.b, env.last))
            self.assertTrue(torch.equal(path.z, -path.a))
            self.assertTrue(torch.equal(path.y, path.a * path.b))
        for left, right in zip(records["split"], records["direct"], strict=True):
            self.assertIsNone(left.next.residual)
            self.assertEqual(right.next.residual[0].numel(), 24)
            self.assertLess(
                max(v["maximum"] for v in o.difference(left, right).values()), h.TOL
            )
        self.assertTrue(
            torch.equal(records["split"][0].logit, records["reset"][0].logit)
        )

    def test_mini_training(self):
        stack = o.t.make(375108)
        wire = (1, -1, 1, 0)
        history = h.y.history(375109, 16, wire, h.COEFF)
        # Every choice of a has the same best expected score, but the second
        # target is a*z, so replacing a logged +1 by the cheaper -1 is wrong.
        q = h.y.VALUES[:, 3:].prod(1).to(o.DT)
        lesson = h.prepare(stack, history, q, 375110)
        self.assertTrue((lesson.first == -1).all())
        self.assertTrue(torch.equal(lesson.second, history.a * history.z))
        self.assertTrue(torch.equal(lesson.route, o.token(history.a, history.z) - 12))
        initial = h.initialize(375111)
        with patch.object(h, "STEPS", 2), patch.object(h, "BATCH", 8):
            models = {
                k: h.learn(stack, lesson, initial, k)
                for k in ("split", "joint", "base")
            }
        for k, fit in models.items():
            self.assertEqual(torch.equal(initial.write, fit.write), k == "base")
            self.assertTrue(all(torch.isfinite(p).all() for p in fit))
        r, env = h.y.draw(375112, 8, wire, h.COEFF)
        result = h.evaluate(stack, models, q, r, env, 375113)
        self.assertEqual(result["metrics"]["bits"]["both"], 8)
        self.assertEqual(result["tests_per_policy"], 16)
        total = h.summarize([result, result])
        self.assertTrue(total["expanded_ok"])
        self.assertFalse(total["strict_direct_gain"])
        self.assertEqual(total["metrics"]["direct"]["leave_net32"], 0)
