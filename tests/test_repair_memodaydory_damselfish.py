import json
import unittest

import rtm_repair_memodaydory_damselfish as d
import torch


class DamselfishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.o.t.setup()
        cls.stack = d.o.t.make(9307001)
        x = torch.arange(48, dtype=d.D).reshape(6, 8).sin()
        report = torch.tensor([1, -1, 1, -1, -1, 1], dtype=d.D)
        cls.data = d.Inputs(x, report)
        cls.delta = torch.arange(24, dtype=d.D).reshape(4, 3, 2).cos() / 4
        cls.head = torch.linspace(-0.6, 0.8, 9, dtype=d.D)
        cls.truth = torch.tensor([-1, 1, 1, 1, -1, -1], dtype=d.D)

    def test_literal_and_direct_state_and_gradients(self):
        tensor = self.delta.clone().requires_grad_()
        literal = d.route(self.stack, self.data, tensor)
        direct = d.route(self.stack, self.data, tensor, "direct")
        for v in d.changes(literal, direct).values():
            self.assertLess(v["maximum"], 1e-10)
        derivatives = []
        for record in (literal, direct):
            objective = d.loss(d.linear(record.h3, self.head), self.truth)
            derivatives.append(torch.autograd.grad(objective, tensor)[0])
        self.assertGreater(float(derivatives[0].abs().max()), 0)
        torch.testing.assert_close(*derivatives, atol=1e-10, rtol=1e-9)
        clean = d.route(self.stack, self.data)
        self.assertGreater(d.changes(literal, clean)["matrix2"]["changed"], 0)
        d.check_clean(self.stack, self.data, clean)

    def test_clean_branch_is_report_blind(self):
        clean = d.route(self.stack, self.data)
        other = d.route(self.stack, self.data.edited())
        self.assertTrue(d.f.equal(clean.h3, other.h3))
        d.f.check((clean.low, clean.middle), (other.low, other.middle))
        shifted = d.route(self.stack, self.data, self.delta)
        inverse = d.route(self.stack, self.data.edited(), -self.delta)
        self.assertTrue(d.f.equal(shifted.h3, inverse.h3))

    def test_disjoint_control_gradients(self):
        self.assertFalse(
            any(w.requires_grad for net in self.stack.nets for w in net.w.values())
        )
        paired = torch.stack((self.head, -self.head))
        params = {
            k: v.clone().requires_grad_()
            for k, v in {
                "native": self.head,
                "tensor": self.delta,
                "input": paired,
                "hidden": paired,
                "retrain": self.head,
            }.items()
        }
        raw = d.scores(self.stack, self.data, d.route(self.stack, self.data).h3, params)
        expected = torch.autograd.grad(
            d.loss(raw["native"], self.truth), params["tensor"], retain_graph=True
        )[0]
        sum(d.loss(logit, self.truth) for logit in raw.values()).backward()
        self.assertTrue(torch.equal(expected, params["tensor"].grad))
        for value in params.values():
            self.assertEqual(value.grad.dtype, d.D)
            self.assertGreater(float(value.grad.abs().max()), 0.0)

    def test_report_selects_both_weight_and_bias(self):
        readout = torch.zeros((2, 9), dtype=d.D)
        readout[0, 0], readout[0, 8] = 1.0, 3.0
        readout[1, 1], readout[1, 8] = 2.0, -4.0
        expected = torch.where(
            self.data.report > 0, self.data.x[:, 0] + 3, 2 * self.data.x[:, 1] - 4
        )
        torch.testing.assert_close(
            d.conditional(self.data.x, self.data.report, readout), expected
        )

    def test_replay_and_delayed_scoring(self):
        paired = torch.stack((self.head, -self.head))
        params = {
            "native": self.head,
            "tensor": self.delta,
            "input": paired,
            "hidden": paired,
            "retrain": self.head,
        }
        predictions, checks = d.commit(self.stack, self.data, params)
        self.assertEqual(checks["restored"], 6)
        self.assertEqual(checks["reapplied"], 6)
        self.assertEqual(checks["ordinary_preserved"], 6)
        self.assertTrue(torch.equal(predictions["direct"], predictions["native"]))
        self.assertTrue(torch.equal(predictions["remove"], predictions["retrain"]))
        wiring = torch.tensor([[0, 0], [1, 0], [1, 1], [1, 0], [0, 1], [0, 0]])
        world = d.World(
            self.data, torch.stack((self.truth, -self.truth), 1), wiring, 9307002
        )
        groups = d.evaluate(world, predictions)
        self.assertEqual(groups["all"]["rows"], 6)
        self.assertEqual(groups["shared"]["rows"], 3)
        self.assertEqual(groups["error"]["rows"], 2)
        self.assertEqual(groups["sensor0"]["rows"] + groups["sensor1"]["rows"], 6)
        for arm, stats in groups["all"]["arms"].items():
            self.assertEqual(
                stats["fixed"] - stats["lost"],
                groups["all"]["arms"]["native"]["hit"] - stats["hit"],
                arm,
            )
        json.dumps({"groups": groups, "audit": checks}, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
