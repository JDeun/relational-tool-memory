import unittest
from itertools import product

import rtm_repair_memodaydory_barracuda as b
import torch


def brute(q, p, mode):
    """Enumerate each fixed decision tree independently with scalar branch costs."""
    options = range(1 if mode.endswith("two") else 0, 6)
    trees = []
    for a, c, d in product(options, repeat=3):
        if (a == 0 and (c or d)) or (mode.startswith("fixed") and c != d):
            continue
        gain = calls = 0.0
        for y, z in product(range(2), repeat=2):
            second = (c, d)[y]
            mass = p * b.LIK[a, y] * b.LIK[second, z]
            scores = (q @ b.MAP) * mass[:, None]
            gain += float(mass.sum()) + float(scores.sum(0).abs().sum()) / 2
            calls += float(mass.sum()) * ((a != 0) + (second != 0))
        trees.append((gain - b.FEE * calls, calls, (a, c, d)))
    best = max(v[0] for v in trees)
    return min((calls, tree) for value, calls, tree in trees if value >= best - b.TOL)[
        1
    ]


class Check(unittest.TestCase):
    def test_enumeration(self):
        q = torch.tensor([[0.0, 0.0], [0.7, -0.1], [0.3, 1.0], [-0.9, 0.6]], dtype=b.D)
        p = torch.tensor([10, 4, 3, 7, 4, 2, 1, 1], dtype=b.D) / 32
        for mode, plan in b.plans(q, p).items():
            for i, query in enumerate(q):
                self.assertEqual(
                    (int(plan.first[i]), *plan.follow[i].tolist()),
                    brute(query, p, mode),
                )

    def test_mapping(self):
        q = torch.tensor([[0.5, -0.7]], dtype=b.D).expand(8, -1)
        post = torch.eye(8, dtype=b.D)
        y = b.direct(q, b.matrix(post))
        for i, (swap, a, c) in enumerate(b.BITS.tolist()):
            self.assertEqual(
                y[i].tolist(),
                [(1 - 2 * a) * float(q[i, swap]), (1 - 2 * c) * float(q[i, 1 - swap])],
            )
        self.assertTrue(torch.equal(y, b.explicit(q, post)))

    def test_log(self):
        plan = b.Plan(torch.tensor([1, 0, 3]), torch.tensor([[3, 5], [0, 0], [2, 0]]))
        log = b.execute(
            plan, torch.tensor([7, 0, 5]), torch.tensor([[0, 0], [1, 1], [1, 0]])
        )
        self.assertEqual(log.cmd.tolist(), [[1, 5], [0, 0], [3, 2]])
        self.assertEqual(log.bit.tolist(), [[1, 0], [0, 0], [0, 0]])
        edited = log.corrected()
        self.assertTrue(torch.equal(log.cmd, edited.cmd))
        self.assertTrue(torch.equal(log.bit, edited.corrected().bit))
        prior = torch.full((8,), 0.125, dtype=b.D)
        self.assertTrue(torch.equal(b.replay(prior, edited)[1], prior))

    def test_small(self):
        with torch.no_grad():
            row = b.study(b.schedule(9303301, 1)[0], 0.2, 0.6, n=11, tr=16, va=8, cal=9)
        self.assertEqual(row["arms"]["direct"]["different"], 0)
        self.assertEqual(row["arms"]["explicit"]["different"], 0)
        self.assertEqual(row["arms"]["fixed_two"]["cost_units"], 22)
        self.assertEqual(row["arms"]["adaptive_two"]["cost_units"], 22)
        self.assertEqual(row["arms"]["skip"]["cost_units"], 0)
        self.assertEqual(
            row["arms"]["adaptive"]["stop"] + row["repairs"]["eligible"], 11
        )
        self.assertAlmostEqual(sum(row["prior"]), 1.0)

    def test_roundoff_in_tied_costs(self):
        x = torch.tensor([[0.0, 0.0, 0.0]], dtype=b.D)
        self.assertEqual(
            int(b.select(x, x + torch.tensor([2 + 1e-15, 2, 2], dtype=b.D))), 0
        )
        p = torch.tensor([11, 4, 3, 7, 4, 2, 1, 1], dtype=b.D) / 33
        tree = b.plans(x[:, :2], p)["adaptive_two"]
        self.assertEqual(tree.first.tolist(), [1])
        self.assertEqual(tree.follow.tolist(), [[1, 1]])
