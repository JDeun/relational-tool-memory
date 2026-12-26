"""Small hand checks for delayed probe corrections."""

import unittest

import rtm_repair_memodaydory_silver as s
import torch


class TestSilver(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([0, 1, 2, 3, 4, 40, 77, 79])
        self.edit = s.record(self.ids)

    def test_slots(self):
        self.assertEqual(self.edit.rows.tolist(), [1, 2, 3, 4, 6, 7])
        self.assertEqual(self.edit.after.tolist(), [2, 1, 4, 3, 76, 78])

    def test_undo_redo(self):
        a, b, c, d = s.revisions(self.ids, self.edit)
        self.assertTrue(torch.equal(a, c))
        self.assertTrue(torch.equal(b, d))
        self.assertFalse(torch.equal(a, b))

    def test_stale(self):
        corrected = s.apply(self.ids, self.edit)
        with self.assertRaises(ValueError):
            s.apply(corrected, self.edit)

    def test_empty(self):
        ids = torch.tensor([0, 5, 35, 40, 75])
        self.assertEqual(s.record(ids).rows.numel(), 0)
        self.assertTrue(torch.equal(ids, s.apply(ids, s.record(ids))))

    def test_score_and_decision(self):
        x = torch.tensor([[0.4, 0.45], [0.5, 0.8], [0.1, 0.1]], dtype=torch.float64)
        y = torch.tensor([[0.5, 0.55], [0.6, 0.7], [0.9, 0.8]], dtype=torch.float64)
        diff = s.changes(s.Trace(x, x, x), s.Trace(x, x, y), torch.tensor([0, 1]))
        self.assertEqual(diff["matrix"]["rows"], 0)
        self.assertEqual(diff["score"]["rows"], 2)
        self.assertEqual(diff["binary"], {"rows": 1, "current": 1, "next": 1})


if __name__ == "__main__":
    unittest.main()
