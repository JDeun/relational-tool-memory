import unittest
from fractions import Fraction as Q
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_whinchat as w
import torch


class NeutralCalibration(unittest.TestCase):
    def test_grid_omits_neutral_and_is_closed_under_swap(self):
        p = w.grid()
        self.assertEqual(len(set(p)), 130)
        self.assertNotIn(Q(1, 2), p)
        self.assertEqual(set(p), {1 - a for a in p})
        self.assertEqual(min(abs(a - Q(1, 2)) for a in p), Q(1, 2**20))
        self.assertTrue(
            torch.equal(w.weights(p).sum(1), torch.ones(len(p), dtype=w.k.DT))
        )

    def test_correlated_offsets_and_unchanged_agreements(self):
        base = torch.tensor(
            [[[-2.0, 0.0, 0.0, 3.0]], [[4.0, 0.0, 0.0, -1.0]]], dtype=w.k.DT
        )
        neutral = torch.tensor([[[2.0, -3.0]], [[1.0, 4.0]]], dtype=w.k.DT)
        values = torch.tensor([[[1.0, -1.0], [-1.0, 1.0]]], dtype=w.k.DT).expand(
            2, -1, -1
        )
        scores = w.corrections(base, neutral + values, neutral, neutral - values)
        self.assertTrue(torch.equal(scores["neutral"][:, :, 1:3], values))
        self.assertTrue(torch.equal(scores["swapped"][:, :, 1:3], 2 * values))
        for score in scores.values():
            self.assertTrue(
                torch.equal(score[:, :, [0, 3]], base.expand(-1, 2, -1)[:, :, [0, 3]])
            )

    def test_sign_tie_and_minima(self):
        metrics = w.statistics(torch.tensor([-0.5, 0.0, 1.0]), torch.tensor([1, 1, -1]))
        self.assertEqual(
            metrics, {"mismatch": 2, "ties": 1, "min_signed": -1, "min_abs": 0}
        )

    def test_counting_and_one_time_table(self):
        costs = w.workload(7)
        self.assertEqual(costs["raw"]["total"], 28)
        self.assertEqual(costs["neutral"]["total"], 32)
        self.assertEqual(costs["swapped"]["total"], 56)
        self.assertEqual(costs["audit_each_path"]["all_reads"], 180)

    def test_each_neutral_table_is_fresh_and_reused(self):
        ones = torch.ones((2, 1, 4, 1), dtype=w.k.DT)
        head = w.u.Linear(torch.ones(1, dtype=w.k.DT), torch.tensor(0.0, dtype=w.k.DT))
        model = SimpleNamespace(
            clean=ones,
            keys={(i, h): None for i in (0, 1) for h in w.k.SITES},
            route=[2, 4],
            heads={key: [head, head] for key in ("base", *w.k.SITES)},
        )

        def fake(stack, tick, h, key, weight, direct):
            score = (h + 1) * weight[..., None]
            return SimpleNamespace(hidden=score[None].expand(2, -1, -1, -1))

        p = [Q(1, 4), Q(3, 4)]
        with patch.object(w.k, "drive", side_effect=fake) as drive:
            z = w.measure(None, model, p, False)
        self.assertEqual(drive.call_count, 18)
        self.assertEqual(sum(len(c.args[4]) == 1 for c in drive.call_args_list), 6)
        self.assertEqual(z["selected"]["neutral"][0, 0, 1].item(), -0.75)
        self.assertEqual(z["selected"]["neutral"][1, 0, 1].item(), -1.25)

    def test_grid_groups_and_direct_sign_mismatch(self):
        p = [Q(1, 4), Q(3, 4), Q(1, 3), Q(2, 3), Q(1, 5), Q(4, 5)]
        y = w.n.channel_rule(p)
        score = y.clone()
        score[0, 0, 1] = 1e-14
        direct = score.clone()
        direct[0, 0, 1] = -1e-14
        result = w.assess(score, direct, y, y[:, :1])
        self.assertEqual(result["vs_direct"], 1)
        self.assertEqual(result["mismatch"], 0)
        self.assertEqual(result["direct_mismatch"], 1)
        self.assertEqual(result["min_signed"], 1e-14)
