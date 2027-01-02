import unittest

import rtm_repair_memodaydory_sumac as s
import torch


class TestSumac(unittest.TestCase):
    def test_ties(self):
        x = torch.tensor(
            [[0.0, 1.0, 1.0 + 5e-13], [1.0, 1.0 + 2e-12, 0.0]], dtype=s.a.DT
        )
        self.assertEqual(s.pick(x).tolist(), [1, 1])
        with self.assertRaises(ArithmeticError):
            s.pick(torch.tensor([float("nan")]))

    def test_uniform(self):
        ans = torch.zeros(1, 4, dtype=s.a.DT)
        joint = torch.full((1, 6, 2, 4), 0.125, dtype=s.a.DT).log()
        after = torch.zeros(1, 12, 4, dtype=s.a.DT)
        self.assertEqual(
            s.neural_policy(ans, joint, after),
            ([[0, 1, 0] + [0] * 12], {"changed": 0, "tv": 0.0}),
        )

    def test_action_ignores_late_change(self):
        ans = torch.tensor([[0.49, 0.49, 0.01, 0.01]], dtype=s.a.DT).log()
        mass = (ans.exp()[:, None, None, :] / 2).expand(1, 6, 2, 4).clone()
        mass[0, 4, :, :2] = torch.tensor([[0.48, 0.01], [0.01, 0.48]], dtype=s.a.DT)
        after = mass.reshape(1, 12, 4).log()
        after[0, 9, 0] = 1.0
        policy, check = s.neural_policy(ans, mass.log(), after)
        self.assertEqual(policy[0][:3], [5, 5, 0])
        self.assertEqual(check["changed"], 1)

    def test_passive_always_allowed(self):
        fit = {"stats": [[2] + [1] * 8] * 32, "port": 0, "cause": "forward"}
        for mode in s.DIRECT:
            self.assertEqual(
                s.symbolic(fit, s.PRIORS[0], mode), [[0, 1, 0] + [0] * 12] * 32
            )
