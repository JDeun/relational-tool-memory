import unittest

import rtm_repair_memodaydory_mooring as m
import rtm_repair_memodaydory_starboard as star
import torch


def as_tensor(counts, role):
    rows = [star.distribution(counts, role, pair) for pair in star.REPLIES]
    return torch.tensor([[float(x) for x in row] for row in rows], dtype=torch.float64)


class MooringTests(unittest.TestCase):
    def test_hand_exact_plans(self):
        cases = [
            ((3, 3, 3, 3), "A"),
            ((5, 0, 5, 2), "A"),
            ((0, 0, 0, 12), "B"),
            ((1, 3, 6, 2), "B"),
        ]
        data = torch.stack([as_tensor(*case) for case in cases])
        for criterion in m.CRITERIA:
            plans = m.plans(data, criterion)
            self.assertEqual(tuple(plans), m.POLICIES)
            for i, case in enumerate(cases):
                exact, _, states = star.compare(*case, criterion)
                for k, ref in exact.items():
                    path = plans[k]
                    self.assertEqual(path.root[i].item(), ref.root)
                    for col, reply in enumerate(star.REPLIES):
                        mask = (0, 2, 1)[ref.root]
                        if ref.root and reply[ref.root - 1] in ref.follow:
                            mask = 3
                        observed = tuple(
                            bit if mask & mark else None
                            for bit, mark in zip(reply, (2, 1), strict=True)
                        )
                        self.assertEqual(path.mask[i, col].item(), mask)
                        self.assertEqual(
                            path.action[i, col].item(), states[observed][0]
                        )

    def test_nonanticipation_and_abstention(self):
        # The second response changes the second answer only in this toy channel.
        data = torch.eye(4, dtype=torch.float64)[[2, 3, 2, 3]][None]
        plans = m.plans(data, "balanced")
        self.assertEqual(m.consensus(plans["both"]).tolist(), [[1, -1]])
        self.assertEqual(plans["adaptive"].root.item(), 2)
        for plan in plans.values():
            self.assertEqual(plan.action.dtype, torch.long)
            self.assertEqual(plan.mask.dtype, torch.long)
            self.assertEqual(plan.root.dtype, torch.long)
            for a in range(4):
                for b in range(4):
                    if ((a ^ b) & int(plan.mask[0, a])) == 0:
                        self.assertEqual(plan.mask[0, a], plan.mask[0, b])
                        self.assertEqual(plan.action[0, a], plan.action[0, b])

    def test_myopic_tie(self):
        data = as_tensor((3, 3, 3, 3), "A")[None]
        p = m.plans(data, "J")
        self.assertEqual(p["greedy"].root.item(), 0)
        self.assertEqual(p["adaptive"].root.item(), 1)
        self.assertEqual(p["adaptive"].mask.tolist(), [[2, 2, 3, 3]])

    def test_tolerant_ties(self):
        data = torch.full((1, 4, 4), 0.25, dtype=torch.float64)
        data[:, :, 0] -= 1e-13
        data[:, :, 3] += 1e-13
        p = m.plans(data, "J")
        self.assertEqual(p["adaptive"].action.tolist(), [[0, 0, 0, 0]])
        self.assertEqual(p["adaptive"].root.item(), 0)

    def test_validation(self):
        x = torch.ones(1, 4, 4, dtype=torch.float64)
        for invalid in (x, x[:, :, :3], x.float() / 4):
            with self.assertRaises(ValueError):
                m.plans(invalid, "H")
        with self.assertRaises(ValueError):
            m.plans(x / 4, "invalid")
