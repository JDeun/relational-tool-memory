"""Network-free causal and counterfactual checks on dedicated fixtures."""

import unittest

import torch
from sgd_attention import Layout, Memory, masks, pairs
from sgd_control import controls
from sgd_source import change, duplicate
from torch.nn.functional import scaled_dot_product_attention


class RevisionTest(unittest.TestCase):
    def test_transition(self):
        self.assertEqual(
            [
                change(set(a), set(b))
                for a, b in [("", ""), ("", "a"), ("ab", "bc"), ("a", "b"), ("a", "")]
            ],
            ["inactive", "new", "kept", "replaced", "removed"],
        )
        self.assertTrue(duplicate(("a", set(range(10))), ("b", set(range(9)))))

    def test_paired(self):
        rows = controls()
        for i in range(0, len(rows), 2):
            l, a = rows[i]
            r, b = rows[i + 1]
            self.assertNotEqual(l.turns[0], r.turns[0])
            self.assertEqual(l.turns[1:8], r.turns[1:8])
            self.assertNotEqual(a[1][0], b[1][0])
            self.assertEqual(a[2:4], b[2:4])
            for states in (a, b):
                self.assertFalse(states[3][0])
                self.assertEqual(states[0], states[4])
                self.assertEqual(len({s[1] for s in states}), 1)

    def test_masks(self):
        plan = Layout([0] * 7, [1, 3, 5], [], [(3, 1), (7, 3)])
        x = torch.manual_seed(474301001)
        f = torch.randn(4, 3, 4, generator=x)
        valid = torch.tensor(
            [[1, 0, 0], [1, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=torch.bool
        )
        pos, b = masks(plan, 2, f, valid)
        self.assertEqual(pos[0, :11].tolist(), list(range(7)) + [3, 3, 7, 7])
        self.assertTrue(
            torch.equal(
                torch.isfinite(b[0, 0, :7, :7]),
                torch.ones(7, 7, dtype=torch.bool).tril(),
            )
        )
        for j in range(7, len(pos[0])):
            allowed = torch.isfinite(b[0, 0, j]).nonzero().flatten().tolist()
            self.assertEqual(allowed, list(range(int(pos[0, j]))) + [j])
        torch.testing.assert_close(b[0, 0, 13, :7], -b[0, 0, 17, :7])
        v = torch.randn(1, 1, b.size(-1), 6)
        a = scaled_dot_product_attention(v, v, v, b)[0, 0, 7]
        v[:, :, 3:7] *= 200
        v[:, :, 8:] *= -80
        torch.testing.assert_close(a, scaled_dot_product_attention(v, v, v, b)[0, 0, 7])

    def test_pairs_and_ridge(self):
        plan = Layout(
            [0] * 5,
            [0, 1, 3],
            [("alpha beta", [(0, 5), (6, 10)], 0), ("gamma", [(0, 5)], 2)],
            [(2, 2), (5, 3)],
        )
        y = [({"alpha"}, {"gamma"}), ({"alpha"}, {"beta"})]
        self.assertEqual(pairs(plan, y), [(0, 0), (1, 1)])
        torch.manual_seed(474301001)
        z = torch.randn(3, 5)
        s = torch.randn(2, 5)
        memory = Memory([z], [s], [plan], [y])
        f, valid = memory.scores(z, s, plan)
        self.assertEqual(f.shape, (4, 3, 4))
        self.assertTrue((f[~valid] == 0).all())
        x = memory.x.double()
        primal = torch.linalg.solve(
            x.T @ x + 0.25 * torch.eye(5, dtype=torch.double), x.T @ memory.t.double()
        )
        torch.testing.assert_close(primal.float(), memory.x.T @ memory.beta)


if __name__ == "__main__":
    unittest.main()
