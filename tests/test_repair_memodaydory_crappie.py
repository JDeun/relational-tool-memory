import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_crappie as c
import torch


class CrappieTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c.o.t.setup()
        cls.seeds = c.schedule(9413001, 1)[0]
        cls.stack = c.o.t.make(cls.seeds["net"])
        signs = torch.tensor([[1, 1], [-1, -1], [1, -1], [-1, 1]], dtype=c.D)
        device = torch.tensor([[-1, 1], [1, -1], [1, 1], [-1, -1]], dtype=c.D)
        cue = torch.tensor([1, 0, 0, 1])
        axis = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0], dtype=c.D)
        noise = torch.arange(32, dtype=c.D).reshape(4, 8).sin()
        cls.events = c.Events(signs * device, cue, noise, axis)
        cls.env = c.Environment(signs, device, 1 - cue, 9413090, 9413091)

    def test_one_bit_before_probe(self):
        probe = c.Probe(self.env)
        action = torch.tensor([0, 1, 0, 1])
        with patch.object(
            c, "instrument_error", return_value=torch.tensor([0, 1, 7, 8])
        ) as errors:
            sample = c.observe(self.events, probe, action)
            errors.assert_called_once_with(self.env.instrument, action)
        self.assertEqual(sample.report.tolist(), [1, -1, -1, -1])
        retained = self.events.reports.gather(1, action[:, None])
        torch.testing.assert_close(
            sample.x, self.events.noise + 2 * retained * self.events.axis
        )
        with self.assertRaises(RuntimeError):
            probe.ask(1 - action)
        with self.assertRaises(ValueError):
            c.Probe(self.env).ask(torch.stack([action, 1 - action], 1))

    def test_untouched_report_never_enters_readout(self):
        action = torch.tensor([0, 0, 1, 1])
        same = self.events.reports.clone()
        same[torch.arange(4), 1 - action] *= -1
        replaced = self.events._replace(reports=same)
        self.assertTrue(c.f.equal(self.events.retain(action), replaced.retain(action)))
        a = c.instrument_error(9413090, action)
        b = c.instrument_error(9413090, torch.zeros_like(action))
        self.assertTrue(torch.equal(a[:2], b[:2]))

    def test_policy_uses_only_final_loss(self):
        logits = torch.tensor([[2, -1], [-1, 2]], dtype=c.D)
        policy = torch.zeros(2, dtype=c.D, requires_grad=True)
        y = torch.ones(2, dtype=c.D)
        cue = torch.tensor([0, 1])
        value = c.expected_loss(logits, cue, policy, y)
        reference = (c.d.loss(logits[:, 0], y) + c.d.loss(logits[:, 1], y)) / 2
        torch.testing.assert_close(value, reference)
        value.backward()
        self.assertEqual(c.choose(cue, -policy.grad).tolist(), [0, 1])
        self.assertEqual(c.choose(cue, policy).tolist(), [0, 0])

    def test_ignore_other_policies_when_backpropagating(self):
        params = c.initialize(self.seeds)
        batch = c.training_examples(self.stack, self.events, self.env)
        losses = c.objectives(self.stack, batch, params)
        losses["native"].backward()
        for key, v in params.items():
            if key in ("native", "uv", "native_policy"):
                self.assertIsNotNone(v.grad)
                self.assertGreater(float(v.grad.abs().max()), 0.0)
            else:
                self.assertIsNone(v.grad)
        (losses["input"] + losses["output"]).backward()
        for v in params.values():
            self.assertTrue(torch.isfinite(v.grad).all())

    def test_single_probe_hard_decisions_and_matched_direct(self):
        params = c.initialize(self.seeds)
        params["native_policy"] = torch.tensor([1, -1], dtype=c.D)
        with (
            patch.object(
                c.Environment, "reveal", side_effect=AssertionError("early question")
            ),
            patch.object(
                c, "instrument_error", wraps=c.instrument_error
            ) as observations,
        ):
            bits, actions, audit = c.commit(self.stack, self.events, self.env, params)
        self.assertEqual(observations.call_count, 6)
        self.assertTrue(
            all(call.args[1].shape == (4,) for call in observations.call_args_list)
        )
        self.assertTrue(torch.equal(bits["native"], bits["direct"]))
        self.assertTrue(torch.equal(actions["native"], self.events.cue))
        self.assertTrue(torch.equal(actions["inverse"], 1 - self.events.cue))
        self.assertEqual(audit["write_effect"]["matrix0"]["changed"], 0)
        self.assertGreater(audit["write_effect"]["matrix2"]["changed"], 0)
        self.assertEqual(audit["direct_error"]["matrix2"]["changed"], 0)
        self.assertEqual(audit["ordinary_preserved"], 4)
        groups = c.grade(self.events, self.env, bits, actions)
        self.assertEqual(groups["all"]["arms"]["inverse"]["useful"], 4)
        self.assertEqual(groups["all"]["arms"]["native"]["first"], 2)
        self.assertEqual(
            groups["selected_queried"]["rows"] + groups["other_queried"]["rows"], 4
        )
        json.dumps([audit, groups], allow_nan=False)


if __name__ == "__main__":
    unittest.main()
