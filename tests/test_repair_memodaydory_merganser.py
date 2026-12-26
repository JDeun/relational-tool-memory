import unittest
from fractions import Fraction as Q
from unittest.mock import patch

import rtm_repair_memodaydory_merganser as m
import torch


class RepairHistory(unittest.TestCase):
    def test_one_report_preserves_other_records(self):
        rows = torch.zeros((1, 10, 6), dtype=torch.bool)
        rows[:, 0, 1] = True
        damaged = m.toggle(rows, (0, 8))
        self.assertEqual(damaged[:, :, 0].nonzero().tolist(), [[0, 0], [0, 8], [0, 9]])
        self.assertTrue(torch.equal(rows[:, :, 1:], damaged[:, :, 1:]))
        self.assertTrue(torch.equal(rows, m.toggle(damaged, (0, 8))))

    def test_one_likelihood_exact_restore(self):
        device = ((Q(3, 4), Q(3, 4), Q(1, 2)), (Q(1, 4), Q(1, 2), Q(3, 4)))
        with patch.object(m.n, "GRID", device):
            original = m.n.calibrate([0, 1])
            updated = m.update(original, 0, 1)
            self.assertEqual(updated, m.n.calibrate([1, 1]))
            self.assertEqual(original, m.update(updated, 1, 0))
            self.assertEqual(sum(updated), 1)

    def test_weighted_support_excludes_irrelevant_column(self):
        device = ((Q(3, 4), Q(3, 4), Q(1, 2)), (Q(1, 4), Q(1, 2), Q(3, 4)))
        rows = torch.zeros((2, 10, 6), dtype=torch.bool)
        rows[0, 8, :5] = True
        rows[1, 9, :3] = True
        with patch.object(m.n, "GRID", device):
            old = m.revise(rows)
            new = m.revise(m.toggle(old.rows, (0, 8), 5), old)
            w, index = m.support(old)
            w2, index2 = m.support(new)
            self.assertEqual(w, w2)
            self.assertTrue(torch.equal(index, index2))
            self.assertEqual(index.tolist(), [5, 0, 6, 9])
            altered = m.revise(m.toggle(rows, (8,)), old)
            self.assertEqual(old.masses, altered.masses)
            self.assertEqual(m.support(altered)[1].tolist(), [4, 1, 7, 8])

    def test_pair_hits_and_changes(self):
        after = torch.tensor([[[1, 1, 1, 1]], [[1, 1, 1, 1]]])
        before = after.clone()
        before[0, 0, 1] = -1
        before[1, 0, 2] = -1
        y = torch.tensor([[1, 1, -1, 1]])
        z = m.changed(before, after, y)
        self.assertEqual((z["fixed"], z["lost"], z["flipped_tools"]), (1, 1, 1))
        self.assertEqual((z["both_before"], z["both_after"]), (2, 3))
        self.assertEqual(z["agree_flipped"], 0)

    def test_simultaneous_from_same_start(self):
        z = torch.ones((2, 3, 4), dtype=torch.double)
        self.assertEqual(m.interaction(z, 2 * z, 3 * z, 4 * z)["nonadditive"], 0)
        clean = 4 * z
        clean[:, 0, 1] += 1
        result = m.interaction(z, 2 * z, 3 * z, clean)
        self.assertEqual(result, {"nonadditive": 2, "tools": 1, "max_abs": 1.0})

    def test_report_generation_separate_shared_sign(self):
        c = torch.tensor([0, 7])
        noise = torch.tensor([[0, 5, 7, 3, 6], [7, 0, 1, 2, 3]])
        sign = torch.tensor([[1], [0]])
        with patch.object(torch, "randint", side_effect=[c, noise, sign]):
            rows, ans = m.generate(None, (Q(1, 2), Q(5, 8), Q(7, 8)), 2)
        self.assertEqual(rows.long().tolist(), [[1, 0, 0, 1, 0, 1], [1, 0, 0, 0, 0, 0]])
        self.assertTrue(torch.equal(ans, m.u.SIGNS.T))

    def test_replay_rebuilds_even_after_deduplicating_tools(self):
        # One environment, first and third tool share the same support row.
        evidence = object()
        support = ((Q(1, 4), Q(3, 4)), torch.tensor([0, 1, 0]))
        head = m.u.Linear(torch.zeros(1, dtype=m.k.DT), torch.tensor(1.0, dtype=m.k.DT))
        out = m.u.Linear(torch.zeros(5, dtype=m.k.DT), torch.tensor(1.0, dtype=m.k.DT))
        model = m.k.Model(
            torch.ones((2, 1, 4, 1), dtype=m.k.DT),
            {},
            None,
            [],
            {"base": [head, head], "output": [out, out]},
            [],
        )

        def stub(stack, model, w, direct=False):
            s = torch.ones((2, 2, 4), dtype=m.k.DT)
            s[:, :, 1] = w[:, 0] - 0.5
            return m.k.Snapshot(
                w, None if direct else w.clone(), (w.clone(),), w, s, m.u.labels(s)
            )

        with (
            patch.object(m, "support", return_value=support),
            patch.object(m.k, "selected", side_effect=stub) as call,
        ):
            before = m.read(None, model, evidence)
            after = m.read(None, model, evidence)
            self.assertEqual(call.call_count, 4)
            self.assertEqual(before.pred["selected"][0, :, 1].tolist(), [-1, 1, -1])
            self.assertEqual(max(m.verify(before, after).values()), 0)
            after.internal.written[1, 0] += 0.01
            with self.assertRaises(ArithmeticError):
                m.verify(before, after)
