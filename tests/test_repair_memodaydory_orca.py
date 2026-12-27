import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_orca as o
import torch


class Decisions(unittest.TestCase):
    def test_seed_audit(self):
        self.assertEqual(len(o.audit_seeds(o.MASTERS)), 4)
        with self.assertRaises(ValueError):
            o.audit_seeds((2001981, 2001983))
        with self.assertRaises(ValueError):
            o.audit_seeds((2001996,))

    def test_reliability(self):
        y = torch.ones(16, dtype=torch.long)
        noise = torch.arange(16)
        for a, expected in ((y, 15), (-y, 8)):
            self.assertEqual(int((o.Device.emit(a, y, y, noise) == y).sum()), expected)
        with self.assertRaises(ValueError):
            o.Device.emit(y * 0, y, y, noise)

    def test_code(self):
        a = torch.tensor([-1, -1, 1, 1])
        z = torch.tensor([-1, 1, -1, 1])
        self.assertEqual(o.token(a, z).tolist(), [12, 13, 14, 15])

    def test_calibrated(self):
        x = o.Inputs(
            torch.tensor([16, 17]), torch.tensor([[1, -1], [-1, 1]], dtype=o.DT)
        )
        calls = []

        def ask(a):
            calls.append(a.tolist())
            return -a

        obs = o.calibrated(x, torch.tensor([-1, 1]), ask, ask)
        self.assertEqual(calls, [[-1, 1], [-1, -1]])
        self.assertEqual(obs.y.tolist(), [1, 1])

    def test_fold(self):
        stack = o.t.make(369911)
        trial = o.draw(369912, 5, 16, (-1, 1), True)
        prefix = o.setup(stack, trial.x)
        fit = o.initialize(369913)
        actual = o.begin(prefix, fit, trial.x.reports, "literal")
        expanded = o.begin(prefix, fit, trial.x.reports, "direct")
        answer = trial.device.first(trial.logged)
        features = o.prepare(stack, prefix, trial.logged, answer)
        forecast = o.training_hidden(
            stack, prefix[1], features, o.write(fit, trial.x.reports), slice(None)
        )
        for i, token in enumerate((o.decision_token(5), o.token(trial.logged, answer))):
            left = o.tick(stack, fit, actual, token, i)
            right = o.tick(stack, fit, expanded, token, i)
            err = o.difference(left, right)
            self.assertLess(max(item["maximum"] for item in err.values()), 1e-10)
            torch.testing.assert_close(forecast[i], left.h3, atol=1e-10, rtol=0)
            self.assertIsNone(left.next.residual)
            actual, expanded = left.next, right.next

    def test_policy_uses_only_selected(self):
        stack = o.t.make(369914)
        trial = o.draw(369915, 3, 20, (1, 1))
        fit = o.initialize(369916)
        for mode in ("literal", "direct", "reset", "off", "drop_b", "negate_b", "base"):
            calls = []

            def oracle(a, calls=calls):
                calls.append(a.clone())
                return -a

            obs, _ = o.policy(
                stack, fit, o.setup(stack, trial.x), trial.x, oracle, oracle, mode
            )
            self.assertEqual(len(calls), 2)
            self.assertTrue(torch.equal(calls[0], obs.a))
            self.assertTrue(torch.equal(calls[1], obs.b))
            self.assertTrue(torch.equal(-obs.a, obs.z))
            self.assertTrue(torch.equal(-obs.b, obs.y))

    def test_tiny_gradient(self):
        stack = o.t.make(369917)
        train = o.draw(369918, 8, 16, (1, -1), True)
        valid = o.draw(369919, 4, 20, (1, -1))
        initial = o.initialize(369920)
        paid = train.device.first(train.logged)
        with patch.object(o, "CHECKPOINTS", (1, 2)), patch.object(o, "BATCH", 4):
            for enable in (True, False):
                fit, meta = o.learn(stack, initial, train, valid, paid, enable)
                self.assertIn(meta["chosen"], (1, 2))
                self.assertEqual(torch.equal(initial.write, fit.write), not enable)
                self.assertTrue(torch.isfinite(fit.write).all())

    def test_tiny_aggregation(self):
        stack = o.t.make(369921)
        case = o.draw(369922, 3, 24, (-1, -1))
        fit = o.initialize(369923)
        row = o.evaluate(stack, fit, fit, torch.tensor([-1, -1]), case)
        total = o.summarize([row, row])
        self.assertTrue(total["expanded_ok"])
        self.assertEqual(total["tests_per_policy"], 12)
        self.assertFalse(total["strict_gain"])
