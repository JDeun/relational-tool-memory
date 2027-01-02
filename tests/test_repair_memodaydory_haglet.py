import json
import math
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_haglet as h
import torch


class HagletTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h.o.t.setup()
        cls.seeds = h.schedule(9423001, 1)[0]
        cls.stack = h.o.t.make(cls.seeds["net"])
        cls.basis = torch.eye(8, dtype=h.D)[:2]
        x = torch.arange(32, dtype=h.D).reshape(4, 8).sin()
        x[:, :2] = torch.tensor(
            [[0.05, -2.0], [-2.0, -1.0], [1.0, -0.05], [1.0, 1.0]], dtype=h.D
        )
        cue = torch.tensor([0, 0, 1, 1])
        cls.data = h.Signals(x, cue, x[:, :2].abs())
        y = torch.tensor([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=h.D)
        polarity = torch.tensor([[-1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=h.D)
        cls.env = h.c.Environment(y, polarity, cue, 9423090, 9423091)

    def test_rule_and_signed_read(self):
        projections, strength = h.known_law(self.data, self.basis, 0)
        for i, row in enumerate(projections.tolist()):
            for j, x in enumerate(row):
                e = 1 / 16 if j == int(self.data.cue[i]) else 1 / 4
                self.assertAlmostEqual(
                    float(strength[i, j]), (1 - 2 * e) * abs(math.tanh(1.25 * x))
                )
        action = strength.argmax(1)
        self.assertEqual(action.tolist(), [1, 0, 0, 1])
        response = torch.tensor([1, -1, -1, 1], dtype=h.D)
        self.assertEqual(
            h.known_read(projections, action, response).tolist(), [-1, 1, -1, 1]
        )

    def test_reply_thresholds_and_budget(self):
        action = torch.tensor([0, 1, 1, 0])
        probe = h.Probe(self.env)
        with patch.object(
            h.c, "instrument_error", return_value=torch.tensor([0, 3, 1, 4])
        ) as noise:
            value = probe.ask(action)
            noise.assert_called_once_with(self.env.instrument, action)
        self.assertEqual(value.tolist(), [1, 1, 1, -1])
        with self.assertRaises(RuntimeError):
            probe.ask(1 - action)
        with self.assertRaises(ValueError):
            h.Probe(self.env).ask(torch.stack([action, action], 1))

    def test_cue_and_strength(self):
        gate = torch.tensor([0.5, -0.5, 1.0], dtype=h.D)
        self.assertEqual(h.choose(self.data, gate[:2]).tolist(), [0, 0, 1, 1])
        self.assertEqual(h.choose(self.data, gate).tolist(), [1, 0, 0, 1])

    def test_nonlinear_write_and_expansion(self):
        rows = torch.eye(8, dtype=h.D)[:2].clone()
        rows[1] = rows[0] * 2
        weights = torch.zeros(2, 2, 8, dtype=h.D)
        weights[0, 0, 0] = weights[0, 1, 2] = 1
        action = torch.zeros(2, dtype=torch.long)
        response = torch.ones(2, dtype=h.D)
        one = h.write(rows, action, response, weights)
        two = h.write(rows, action, response, weights, expanded=True)
        torch.testing.assert_close(one, two)
        self.assertAlmostEqual(float(one[0, 2]), math.tanh(1))
        self.assertNotAlmostEqual(float(one[1, 2]), 2 * float(one[0, 2]))

    def test_separate_gradients(self):
        params = h.initialize(self.seeds)
        training = h.training_examples(self.stack, self.data, self.env)
        losses = h.objectives(self.stack, training, params)
        losses["native"].backward(retain_graph=True)
        for k, v in params.items():
            if k.startswith("native"):
                self.assertGreater(float(v.grad.abs().max()), 0)
            elif v.grad is not None:
                self.assertEqual(float(v.grad.abs().max()), 0)
        sum(v for k, v in losses.items() if k != "native").backward()
        for k, v in params.items():
            self.assertTrue(torch.isfinite(v.grad).all(), k)
            self.assertGreater(float(v.grad.abs().max()), 0, k)

    def test_one_shot_and_state_audit(self):
        params = h.initialize(self.seeds)
        with (
            patch.object(
                h.c.Environment, "reveal", side_effect=AssertionError("early question")
            ),
            patch.object(h.c, "instrument_error", wraps=h.c.instrument_error) as noise,
        ):
            bits, actions, strength, audit = h.commit(
                self.stack, self.data, self.env, params, self.basis, 0
            )
        self.assertEqual(noise.call_count, 6)
        self.assertTrue(
            all(call.args[1].shape == (4,) for call in noise.call_args_list)
        )
        self.assertTrue(torch.equal(bits["native"], bits["direct"]))
        self.assertTrue(torch.equal(actions["inverse"], 1 - actions["native"]))
        self.assertEqual(audit["write_effect"]["matrix0"]["changed"], 0)
        self.assertGreater(audit["write_effect"]["matrix2"]["changed"], 0)
        self.assertEqual(audit["direct_error"]["matrix2"]["changed"], 0)
        self.assertEqual(audit["ordinary_preserved"], 4)
        groups = h.grade(self.data, self.env, bits, actions, strength)
        self.assertEqual(groups["override"]["rows"], 2)
        all_arms = groups["all"]["arms"]
        self.assertEqual(all_arms["oracle"]["optimal_action"], 4)
        self.assertEqual(all_arms["oracle"]["oracle_bit"], 4)
        self.assertAlmostEqual(
            all_arms["oracle"]["known_expected_hits_for_action"],
            2 + 0.25 * float(strength.max(1).values.sum()),
        )
        json.dumps([groups, audit], allow_nan=False)


if __name__ == "__main__":
    unittest.main()
