import unittest

import rtm_repair_memodaydory_stargazer as m
import torch


class SmallChecks(unittest.TestCase):
    def test_tolerance(self):
        values = torch.tensor([[0, m.TOL], [0, 2 * m.TOL], [0, 0]], dtype=m.DT)
        result = m.choose(values)
        self.assertEqual(result.sign.tolist(), [1, -1, 1])
        self.assertEqual(result.tied.tolist(), [True, False, True])

    def test_role_likelihood(self):
        obs = torch.ones((1, 3, 5), dtype=m.DT)
        p = m.fit(obs)
        self.assertAlmostEqual(float(p[0, 1] / p[0, 5]), 391 / 121)
        no_link = torch.zeros_like(p)
        no_link[:, 0] = 1
        prob = m.distribution(no_link, obs)
        torch.testing.assert_close(prob @ m.CUBE, torch.full((1, 3), 0.25, dtype=m.DT))

    def test_antipodes_without_feedback(self):
        prob = torch.full((1, 8), 1 / 8, dtype=m.DT)
        q = torch.tensor([[1.0, 0.0, 0.0]], dtype=m.DT)
        rows, first = m.first_stage(prob, q)
        second = m.second_stage(rows, first, -q)
        self.assertTrue(all(int(c.sign) == 1 and bool(c.tied) for c in first.values()))
        self.assertEqual(int(second["individual"].sign), 1)
        for name in m.ARMS[1:]:
            self.assertEqual(int(second[name].sign), -1)
        self.assertEqual(float(rows.sum()), 1)

    def test_weighted_first_against_explicit_states(self):
        prob = torch.tensor([[1, 4, 9, 2, 1, 2, 3, 5]], dtype=m.DT) / 27
        q = torch.tensor([[1.0, 1.0, -1.0]], dtype=m.DT)
        _, first = m.first_stage(prob, q)
        weights, _ = m.quadrature()
        assert len(weights) == 14
        for name, bonus in (("joint", 0), ("sum_plus_pair", 1)):
            scores = {}
            for r in (1, -1):
                total = 0.0
                for direction, weight in zip(
                    m.ice.QUESTIONS, weights.tolist(), strict=True
                ):
                    best = []
                    for s in (1, -1):
                        score = 0.0
                        for state, p in zip(
                            m.ice.STATES, prob[0].tolist(), strict=True
                        ):
                            a = r * m.ice.dot(state, (1, 1, -1)) > 0
                            b = s * m.ice.dot(state, direction) > 0
                            score += p * (a * b + bonus * (a + b))
                        best.append(score)
                    total += weight * max(best)
                scores[r] = total
            self.assertEqual(
                int(first[name].sign), 1 if scores[1] >= scores[-1] - m.TOL else -1
            )
