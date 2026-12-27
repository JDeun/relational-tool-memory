import unittest
from contextlib import ExitStack
from unittest.mock import patch

import rtm_repair_memodaydory_cuttlefish as c
import torch

s, o = c.s, c.o


class OneShot:
    def __init__(self):
        self.a = self.b = None

    def ask(self, a):
        if self.a is not None:
            raise AssertionError("unpaid alternate")
        self.a = a.clone()
        return -a

    def finish(self, a, b):
        if self.b is not None or not torch.equal(a, self.a):
            raise AssertionError("incompatible action")
        self.b = b.clone()
        return a * b


class Columns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = o.t.make(380101)
        cls.r = torch.tensor([[1, -1, -1], [-1, -1, 1], [1, 1, 1], [-1, 1, -1]])
        cls.rule = s.Rule(-1, torch.tensor([0, 1, 1, 0]), torch.tensor([-1, -1, 1, 1]))
        lo, *cls.upper = o.setup(cls.stack, o.Inputs(torch.arange(24, 28), None))
        cls.x = cls.stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(4)]
        cls.lower = o.project(cls.stack.nets[0], lo, cls.x)

    def test_seed_audit(self):
        table = c.audit_seeds(c.MASTERS)
        self.assertEqual(len({v for row in table for v in row.values()}), 32)
        with self.assertRaises(ValueError):
            c.audit_seeds((2105001, 2105004))
        with self.assertRaises(ValueError):
            c.audit_seeds((2105997,))

    def test_axis_energy_and_preservation(self):
        axis = c.current_axis(self.lower.q)
        self.assertLess(float((axis * self.lower.q[:, 1:3]).sum(-1).abs().max()), 1e-12)
        for size in c.SIZES:
            only = s.write(self.lower, self.r, size)
            _, reference = s.read(self.lower, only, False)
            for mode in c.MODES:
                delta = c.write(self.lower, self.r, size, mode)
                self.assertTrue(torch.equal(delta[:, 0], only[:, 0]))
                norm = delta[:, :3].square().sum((-1, -2))
                torch.testing.assert_close(
                    norm, torch.full_like(norm, size**2), rtol=0, atol=1e-11
                )
                _, read = s.read(self.lower, delta, False)
                torch.testing.assert_close(read, reference, rtol=0, atol=1e-12)
                if mode == "choice":
                    indices = delta[:, 1:3].norm(dim=2).argmax(-1)
                    self.assertTrue(torch.equal(indices, (self.r[:, :2] > 0).long()))

    def test_unknown_orientation(self):
        for mode in c.MODES:
            delta = c.write(self.lower, self.r, 4, mode)
            oriented = (delta[:, 1:3] * c.current_axis(self.lower.q)[..., None]).sum(-2)
            for gain in (-2.0, 0.5):
                out = o.b.classify(c.decode(gain * oriented, mode))
                self.assertTrue(torch.equal(out, self.r[:, :2]))

    def test_no_future_access(self):
        with ExitStack() as scope:
            for name in ("future_axes", "directions", "pack", "unpack", "direct"):
                scope.enter_context(
                    patch.object(s, name, side_effect=AssertionError(name))
                )
            transport = scope.enter_context(
                patch.object(o, "transport", wraps=o.transport)
            )
            paths = c.candidates(
                self.stack, self.rule, self.upper, self.x, self.lower, self.r, OneShot()
            )
            self.assertEqual(len(paths), 4)
            self.assertEqual(transport.call_count, 4)
            for obs, _, stats in paths.values():
                self.assertTrue(torch.equal(obs.z, -obs.a))
                self.assertLess(stats["exact_maximum"], s.TOL)
                self.assertFalse(any(stats["mismatch"].values()))

    def test_prospective_controls_only_after_candidates(self):
        order = []

        def track(func):
            def checked(*args, **kwargs):
                order.append(func.__name__)
                return func(*args, **kwargs)

            return checked

        with (
            patch.object(c, "rollout", track(c.rollout)),
            patch.object(s, "future_axes", track(s.future_axes)),
            patch.object(s, "direct", track(s.direct)),
        ):
            row = c.evaluate(self.stack, self.rule, self.r, OneShot(), 380102)
        self.assertEqual(order, ["rollout"] * 8 + ["direct", "future_axes"])
        summary = s.summarize([row, row])
        self.assertEqual(len(summary["results"]), 8)
        for path in summary["results"].values():
            self.assertTrue(path["expanded_ok"])
            self.assertEqual(path["first_only"]["changed"], 0)
        self.assertEqual(summary["auxiliary"]["choice"]["sign_bytes"], 0)
        self.assertEqual(summary["auxiliary"]["pair"]["future"], 0)
        self.assertEqual(summary["auxiliary"]["aligned"]["sign_bytes"], 8)
        self.assertEqual(summary["auxiliary"]["simple"]["future"], 32)

    def test_both_groups_required(self):
        rows = {
            g: {
                "events": 4,
                "results": {
                    f"{name}_{size}": {"metrics": {"both": 4}}
                    for name in c.MODES
                    for size in c.SIZES
                },
            }
            for g in ("dev", "test")
        }
        rows["dev"]["results"]["pair_4"]["metrics"]["both"] = 3
        rows["test"]["results"]["choice_32"]["metrics"]["both"] = 2
        self.assertEqual(c.matched(rows), ["pair_32", "choice_4"])
