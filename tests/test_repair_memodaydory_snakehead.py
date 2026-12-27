import unittest

import rtm_repair_memodaydory_snakehead as s
import torch


class Test(unittest.TestCase):
    def setUp(self):
        self.p = torch.arange(1, 9, dtype=s.D).flip(0) / 36
        self.c = torch.zeros(1, 8, 2, dtype=torch.long)

    def test_uniform(self):
        state = s.narrow(self.c, self.p, "free")
        torch.testing.assert_close(state.gain, torch.full((1, 8), 3 / 64, dtype=s.D))
        self.c[0, 1, 1] = 1
        state = s.narrow(self.c, self.p, "free")
        self.assertEqual(float(state.gain[0, 1]), 0)

    def test_overlap(self):
        for rule in s.RULES:
            w = s.full(self.c, self.p, rule)
            self.assertAlmostEqual(float(w.sum()), 1)
        self.assertAlmostEqual(
            float(s.full(self.c, self.p, "mix")[0, s.rf.OLD].sum()), 0.75 + 0.25 / 32
        )

    def test_ledger(self):
        events = [
            (torch.tensor([i]), torch.tensor([j]))
            for i, j in [(5, 1), (3, 0), (5, 0), (3, 0), (7, 1), (7, 0), (2, 0)]
        ]
        c = s.rebuild(events, 1)
        self.assertEqual(s.revise(c, events, self.p)["verified"], 1)
        for r in s.RULES:
            s.verify(s.narrow(c, self.p, r), s.wide(s.full(c, self.p, r)), c)

    def test_no_truth_feedback(self):
        case = s.rf.Trial(
            self.p, s.rf.PAST[:1], torch.tensor([[1, 2, 3, 0, 0]]), torch.ones(1, 5)
        )
        changed = case._replace(questions=case.questions + 1)
        a, b = (s.run(t, "mix", "gain") for t in (case, changed))
        self.assertTrue(torch.equal(a.checkpoints[5][1], b.checkpoints[5][1]))
        self.assertEqual(a.edits, b.edits)
