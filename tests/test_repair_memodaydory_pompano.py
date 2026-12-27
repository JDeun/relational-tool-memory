import unittest

import rtm_repair_memodaydory_pompano as p
import torch


class Composition(unittest.TestCase):
    def test_states(self):
        self.assertEqual(p.combinations(p.A, p.B)[1], (15, 2, 5, 10))
        self.assertEqual(p.combinations(p.A, p.B)[2], (11, 7, 14, 15))
        self.assertEqual(p.CROSS[0].tolist(), [225 / 256, 15 / 256, 15 / 256, 1 / 256])

    def test_passive(self):
        z = p.initial()
        change = torch.tensor([1, 1, 3, 3], dtype=p.D).log()
        v, clips = p.update(z, change.expand(p.N, -1))
        self.assertEqual(clips, 0)
        self.assertTrue(torch.allclose(v[0], torch.tensor([1, 1, 3, 3], dtype=p.D) / 8))
        self.assertAlmostEqual(float(v[2, 3]), 0.75)
        self.assertEqual(p.move(v, v)[2, 1], 0)
        self.assertTrue(torch.equal(p.move(v, v)[3], z[3]))

    def test_stream(self):
        row = p.stream(p.o.seeds(4106001, 1)[0], p.A, (1, 2, 1), 8)
        summary = p.study([row])["summary"]
        direct = summary["direct"]
        self.assertEqual(direct["different_answers"] + direct["different_action"], 0)
        self.assertEqual(direct["enet_gap"], 0)
        for data in summary.values():
            self.assertTrue(0 <= data["epair"] <= 32)
            self.assertAlmostEqual(data["epair"] - data["enet"], data["fee256"] / 256)
            self.assertEqual(data["enet_loo"], 0)
