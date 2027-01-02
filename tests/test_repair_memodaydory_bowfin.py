import json
import unittest

import rtm_repair_memodaydory_bowfin as b
import torch


class BowfinTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b.o.t.setup()
        cls.stack = b.o.t.make(9308001)
        x = torch.arange(32, dtype=b.D).reshape(4, 8).cos()
        report = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=b.D)
        cls.data = b.d.Inputs(x, report)
        cls.head = torch.linspace(-0.3, 0.65, 9, dtype=b.D)
        cls.uv = torch.sin(torch.arange(16, dtype=b.D)).reshape(2, 8) / 5
        cls.target = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=b.D)

    def manual_params(self):
        pair = torch.stack((self.head, -self.head))
        old = torch.arange(24, dtype=b.D).reshape(4, 3, 2) / 100
        return {
            k: v.clone().requires_grad_()
            for k, v in {
                "native": self.head,
                "early": self.head,
                "old": self.head,
                "retrain": self.head,
                "uv": self.uv,
                "early_uv": self.uv,
                "tensor": old,
                "h1": pair,
                "input": pair,
                "hidden": pair,
            }.items()
        }

    def test_nonsymmetric_orientation_and_intercept(self):
        uv = torch.eye(8, dtype=b.D)[:2]
        expected = self.data.x.clone()
        expected[:, 1] += self.data.report * self.data.x[:, 0]
        for method in (b.residual, b.transform):
            torch.testing.assert_close(
                method(self.data.x, self.data.report, uv), expected
            )
        heads = b.contracted(uv, self.head)
        self.assertTrue(torch.equal(heads[:, 8], self.head[8].expand(2)))
        torch.testing.assert_close(
            b.d.conditional(self.data.x, self.data.report, heads),
            b.d.linear(expected, self.head),
        )

    def test_dense_equivalence_and_actual_middle_update(self):
        clean = b.d.route(self.stack, self.data)
        uv = self.uv.clone().requires_grad_()
        literal = b.route(self.stack, clean, self.data.report, uv)
        direct = b.route(self.stack, clean, self.data.report, uv, True)
        for diff in b.d.changes(literal, direct).values():
            self.assertLess(diff["maximum"], 1e-10)
        effect = b.d.changes(literal, clean)
        self.assertEqual(effect["matrix0"]["changed"], 0)
        self.assertGreater(effect["matrix2"]["changed"], 0)
        gradients = []
        for path in (literal, direct):
            loss = b.d.loss(b.d.linear(path.h3, self.head), self.target)
            gradients.append(torch.autograd.grad(loss, uv)[0])
        self.assertTrue((gradients[0].abs().sum(1) > 0).all())
        torch.testing.assert_close(*gradients, atol=1e-10, rtol=1e-9)
        b.d.check_clean(self.stack, self.data, clean)

    def test_disjoint_arms(self):
        params = self.manual_params()
        clean = b.d.route(self.stack, self.data)
        scores = b.scores(self.stack, self.data, clean.h1, clean.h3, params)
        self.assertEqual(
            set(scores), {"native", "early", "old", "hidden", "h1", "input", "retrain"}
        )
        expected = torch.autograd.grad(
            b.d.loss(scores["native"], self.target), params["uv"], retain_graph=True
        )[0]
        sum(b.d.loss(v, self.target) for v in scores.values()).backward()
        torch.testing.assert_close(params["uv"].grad, expected, rtol=0, atol=0)
        for name, param in params.items():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_repair_and_comparators(self):
        bits, audit = b.commit(self.stack, self.data, self.manual_params())
        self.assertTrue(torch.equal(bits["native"], bits["direct"]))
        self.assertTrue(torch.equal(bits["early"], bits["early_direct"]))
        self.assertTrue(torch.equal(bits["remove"], bits["retrain"]))
        for k in ("ordinary_preserved", "restored", "reapplied"):
            self.assertEqual(audit[k], len(self.target))
        self.assertEqual(audit["early_disagreement"], 0)
        self.assertGreater(audit["edited_matrix2"]["changed"], 0)
        json.dumps(b.d.audit([{"audit": audit}]), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
