import unittest

import rtm_repair_memodaydory_lungfish as l
import torch


class Transfer(unittest.TestCase):
    def test_analytical(self):
        y = torch.tensor([[2.0, 0.0, 1.0]], dtype=l.D)
        p = l.policy_prior(torch.ones(9, dtype=l.D) / 9, "keep")
        b = l.prior(y, p)
        self.assertAlmostEqual(float(b.mean()[0, 0]), 1.6)
        joint = l.condition(b, torch.tensor([1]), torch.tensor([1.0], dtype=l.D))
        self.assertAlmostEqual(float(joint.mean()[0, 0]), 4 / 3)
        self.assertAlmostEqual(float(joint.var[0, 0, 0]), 1 / 9)
        self.assertTrue(
            l.same(b, l.condition(b, torch.tensor([0]), torch.tensor([0.0])))
        )

    def test_reversal(self):
        pi = torch.zeros(9, dtype=l.D)
        pi[0] = pi[4] = 0.5
        prior = l.prior(torch.ones(2, 3, dtype=l.D), pi)
        b = l.condition(prior, torch.tensor([1, 1]), torch.tensor([1.0, -1.0]))
        self.assertGreater(b.mean()[0, 1], 0)
        self.assertLess(b.mean()[1, 1], 0)
        self.assertTrue(
            torch.equal(
                l.predict(b, torch.tensor([[0.0, 1.0, 0.0]] * 2, dtype=l.D)),
                torch.tensor([1, -1]),
            )
        )

    def test_single_action(self):
        dev = l.Device(l.plan(4208001, 1)[0], 3, True)
        act = torch.tensor([0, 1, 2])
        y = dev.read(act)
        self.assertEqual(float(y[0]), 0.0)
        with self.assertRaises(ValueError):
            dev.read(act)

    def test_small(self):
        row = l.study(l.plan(4208011, 1)[0], False, 12, 20, 24, 12, (2,))
        for h in (1, 4):
            score = l.summary([row], h)
            self.assertEqual(score["direct"]["different"], 0)
            self.assertEqual(score["axis1"]["paid"], 12)
            self.assertEqual(score["stop"]["paid"], 0)
