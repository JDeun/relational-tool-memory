import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_wrasse as w
import torch

s, o = w.s, w.o


class Column(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = o.t.make(3839101)
        cls.r, cls.env = w.y.draw(3839102, 4, (1, -1, 1, 0), w.COEFF)
        cls.rule = s.Rule(-1, torch.tensor([0, 1, 0, 1]), torch.tensor([-1, -1, 1, -1]))
        lo, *cls.upper = o.setup(cls.stack, o.Inputs(torch.arange(24, 28), None))
        cls.x = cls.stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(4)]
        cls.lower = o.project(cls.stack.nets[0], lo, cls.x)

    def test_seeds(self):
        self.assertEqual(
            len({v for p in w.audit_seeds(w.MASTERS) for v in p.values()}), 32
        )
        with self.assertRaises(ValueError):
            w.audit_seeds((2107001, 2107004))
        with self.assertRaises(ValueError):
            w.audit_seeds((2107997,))

    def test_solve_and_singular(self):
        q = torch.tensor([0.0, 0.0, 1.0], dtype=o.DT).expand(4, -1)
        axis = torch.tensor([[1.0, 0.0, 1.0], [0.0, 2.0, 1.0]], dtype=o.DT).repeat(
            4, 1, 1
        )
        axis[1, 1] = axis[1, 0]
        axis[2, 0, 0] = float("nan")
        axis[3] = 0
        sol = w.solve(q, axis, torch.tensor([[1, -1]] * 4))
        self.assertEqual(sol.valid.tolist(), [True, False, False, False])
        self.assertEqual(sol.condition[0].item(), 2.0)
        self.assertEqual(sol.delta[0].tolist(), [1.0, -0.5, 0.0])
        self.assertEqual(sol.delta[1:].count_nonzero().item(), 0)

    def test_actual_signed_plan(self):
        a, target = w.plan(self.rule, self.r)
        axes = w.future(self.stack.nets[0], self.lower.cache.tail, a)
        sol = w.solve(self.lower.q[:, w.HEAD], axes, target)
        self.assertTrue(sol.valid.all())
        self.assertLess(
            float((sol.delta * self.lower.q[:, w.HEAD]).sum(1).abs().max()), 1e-9
        )
        torch.testing.assert_close(
            (axes * sol.delta[:, None]).sum(2), target.to(o.DT), atol=1e-9, rtol=0
        )

    def test_round_only_stored_column(self):
        delta = torch.tensor(
            [[123.412, 0.0, 0.0], [1e6, 1.0, -1.0], [0.1, -0.2, 0.5], [0.0, 0.0, 0.0]],
            dtype=o.DT,
        )
        sol = w.Solution(delta, torch.ones(4), torch.tensor([True, True, True, False]))
        base = self.lower.cache.state
        for mode, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            stored, actual, ok = w.store(self.lower, sol, mode)
            self.assertEqual(ok.tolist(), [True, mode == "bf16", True, False])
            expected = base.clone()
            expected[ok, w.HEAD, :, 0] = (
                (base[ok, w.HEAD, :, 0] + delta[ok]).to(dtype).to(o.DT)
            )
            self.assertTrue(torch.equal(stored.cache.state, expected))
            self.assertTrue(torch.equal(actual, expected - base))
        _, clipped, _ = w.store(self.lower, sol, "cap32")
        self.assertAlmostEqual(clipped[0].norm().item(), 32.0)
        self.assertAlmostEqual(clipped[1].norm().item(), 32.0)
        self.assertAlmostEqual(clipped[2].norm().item(), delta[2].norm().item())

    def test_all_invalid_zero_success(self):
        sol = w.Solution(
            torch.zeros((4, 3), dtype=o.DT),
            torch.zeros(4),
            torch.zeros(4, dtype=torch.bool),
        )
        with patch.object(w, "solve", return_value=sol):
            row = w.evaluate(self.stack, self.rule, self.r, self.env, 3839103)
        for result in w.summarize([row])["results"].values():
            self.assertEqual(result["invalid"], 4)
            self.assertEqual(result["second_tests"], 0)
            self.assertEqual(result["metrics"]["hits"], 0)
            self.assertEqual(result["metrics"]["both"], 0)
            self.assertFalse(result["expanded_ok"])

    def test_small_evaluation(self):
        with patch.object(o, "transport", wraps=o.transport) as moved:
            row = w.evaluate(self.stack, self.rule, self.r, self.env, 3839104)
        self.assertEqual(moved.call_count, 4)
        total = w.summarize([row, row])
        self.assertEqual(total["events"], 8)
        self.assertEqual(total["results"]["fp64"]["first"]["raw"]["changed"], 0)
        self.assertEqual(total["results"]["fp64"]["increment_error"]["changed"], 0)
        for mode, result in total["results"].items():
            self.assertTrue(result["expanded_ok"])
            self.assertEqual(result["valid"], 8)
            if mode != "fp64":
                self.assertEqual(result["vs_fp64"]["compared"], 8)
