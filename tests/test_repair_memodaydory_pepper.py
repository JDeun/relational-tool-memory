"""Small hand-built FENNEL tables for PEPPER's target and sampling logic."""

import math
import unittest

import rtm_repair_memodaydory_pepper as pepper
import torch


def teacher():
    now = ["1/20", "3/20", "1/10", "1/5"]
    minus = ["1/20", "3/20", "0", "0"]
    plus = ["0", "0", "1/10", "1/5"]
    h = [-1, 1, -1, 1, 1]
    return {"1/8": [{"h": h, "mass": [now] + [minus, plus] * 6}]}


class PepperTest(unittest.TestCase):
    def test_fractional_masses_and_branch_order(self):
        z, q, now, links = pepper.pack(teacher())
        self.assertEqual(z.tolist(), [[-1, 1, -1, 1, 1]])
        self.assertEqual(q.tolist(), [0.125])
        self.assertEqual(now.tolist(), [[0.1, 0.3, 0.2, 0.4]])
        self.assertEqual(links.shape, (1, 6, 2, 4))
        self.assertEqual(links[0, 5, 1].tolist(), [0, 0, 0.2, 0.4])
        for t in (z, q, now, links):
            self.assertEqual(t.dtype, torch.float64)

    def test_conditional_targets_and_repeatability(self):
        (batch,) = pepper.batches(teacher(), 7, steps=1)
        (again,) = pepper.batches(teacher(), 7, steps=1)
        for t, other in zip(batch, again, strict=True):
            self.assertTrue(torch.equal(t, other))
        z, q, actions, signs, now, links, later = batch
        self.assertEqual(z.shape, (64, 5))
        self.assertEqual(q.shape, (64,))
        self.assertEqual(now.shape, (64, 4))
        self.assertEqual(links.shape, (64, 6, 2, 4))
        self.assertEqual(actions.dtype, torch.long)
        self.assertEqual(signs.dtype, torch.long)
        self.assertEqual(set(actions.tolist()), set(range(6)))
        self.assertEqual(set(signs.tolist()), {0, 1})
        expected = torch.tensor(
            [[1 / 4, 3 / 4, 0, 0], [0, 0, 1 / 3, 2 / 3]], dtype=torch.float64
        )
        torch.testing.assert_close(later, expected[signs])

    def test_only_possible_sign_for_each_action(self):
        grids = teacher()
        mass = grids["1/8"][0]["mass"]
        for j in range(6):
            mass[1 + 2 * j + j % 2] = mass[0]
            mass[2 + 2 * j - j % 2] = ["0"] * 4
        _, _, actions, signs, now, _, later = pepper.batches(grids, 1, steps=1)[0]
        self.assertTrue(torch.equal(signs, actions % 2))
        torch.testing.assert_close(later, now)

    def test_inconsistent_action_rejected(self):
        grids = teacher()
        grids["1/8"][0]["mass"][1][0] = "1/10"
        with self.assertRaises(ArithmeticError):
            pepper.pack(grids)

    def test_uniform_anise_predictions(self):
        batch = tuple(t[:2] for t in pepper.batches(teacher(), 3, steps=1)[0])
        params = [torch.zeros_like(t) for t in pepper.a.r.parameters(3)]
        loss = pepper.a.loss(None, params, "direct", batch, exact=True)
        self.assertAlmostEqual(loss.item(), math.log(4) + math.log(8) + math.log(4))
