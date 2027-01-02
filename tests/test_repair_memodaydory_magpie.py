import unittest

import rtm_repair_memodaydory_magpie as m
import torch


class Counts(unittest.TestCase):
    def test_record(self):
        words = torch.tensor([[21, 13, 14, 14, 11]])
        bad = m.damaged(words)
        self.assertEqual(bad.tolist(), [[21, 13, 13, 14, 11]])
        self.assertTrue(torch.equal(m.damaged(bad), words))
        self.assertEqual(int(words[0, 2]), 14)

    def test_change(self):
        c = m.k.g.cache.Cache(
            torch.zeros((1, 1)), torch.zeros((1, 1, 2, 2), dtype=m.k.DT)
        )
        idx = torch.tensor([1, 0, 3])
        x = m.edit_count(c, idx, torch.tensor([-2.0]))
        self.assertEqual(m.slots(x, idx).tolist(), [[0.0, -2 * m.STEP, 0.0]])
        self.assertEqual(float(c.state.abs().max()), 0.0)
        y = m.edit_count(x, idx, torch.tensor([2.0]))
        self.assertEqual(m.compare(y, c, idx)["state"], 0.0)

    def test_irrelevant(self):
        idx = torch.tensor([1, 0, 3])
        c = m.k.g.cache.Cache(
            torch.zeros((1, 1)), torch.zeros((1, 1, 2, 2), dtype=m.k.DT)
        )
        d = c._replace(state=c.state.clone())
        d.state[0, 0, 1, 0] = 1
        result = m.compare(d, c, idx)
        self.assertEqual(result["slot"], 0.0)
        self.assertEqual(result["state"], 1.0)
        self.assertEqual(result["prediction"], 0)

    def test_score(self):
        t = torch.tensor([[-1, -1, 1], [1, -1, 1]])
        p = m.classify(torch.tensor([[-1, -1, 1], [0, 1, -1]]))
        self.assertEqual(m.metrics(p, t), {"hits": 4, "joint": 1, "each": [2, 1, 1]})
