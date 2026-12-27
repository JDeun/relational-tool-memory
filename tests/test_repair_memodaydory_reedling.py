import unittest

import rtm_repair_memodaydory_reedling as r
import torch


class Gate(unittest.TestCase):
    def test_equal(self):
        p = torch.ones((2, 8), dtype=r.n.D) / 8
        gain = torch.tensor([0.5, 0.75], dtype=r.n.D)
        s = r.scores(*r.merge(p), gain)
        self.assertTrue(torch.equal(s, p @ r.MASK * gain[r.KIND]))
        self.assertEqual(r.arg(s).tolist(), [0, 0])

    def test_single(self):
        p = torch.eye(8, dtype=r.n.D)
        gain = torch.tensor([0.5, 0.75], dtype=r.n.D)
        moved = r.scores(*r.merge(p), gain)
        self.assertEqual(r.arg(moved).tolist(), list(range(4, 12)))

    def test_permute(self):
        order = r.n.REL.flip(0).expand(2, 8)
        p = torch.eye(8, dtype=r.n.D)[:1]
        world = r.World(
            order, torch.ones((2, 12), dtype=r.n.D), torch.ones((2, 12, 8), dtype=r.n.D)
        )
        u, v = torch.eye(8, dtype=r.n.D)[:2]
        theta = torch.zeros(2, dtype=r.n.D)
        weights = torch.tensor([0.5, 0.75], dtype=r.n.D)
        state = r.run(world, p, "adapter", (u, v, theta), u, weights)
        self.assertEqual(state[4].tolist(), [11, 11])
        self.assertTrue(
            torch.equal(r.direct(world, p, (u, v, theta), weights)[0], state[3])
        )
