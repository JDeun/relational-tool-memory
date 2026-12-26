import unittest

import rtm_repair_memodaydory_carina as c
import torch


class CarinaTest(unittest.TestCase):
    def test_threshold(self):
        b = c.k.GRID.new_tensor([-1, -1 / 9, 0, 1 / 9, 1])
        plan = c.plan(b, "F", 1)
        self.assertEqual(plan.actions[:, 0].tolist(), [1, 0, 0, 0, 1])
        self.assertEqual(int(plan.actions[:, 1:].sum()), 0)
        expected = c.expect(plan, b, "F")
        torch.testing.assert_close(
            expected[:, 0], b.new_tensor([73 / 128, 0.5, 0.5, 0.5, 73 / 128])
        )

    def test_same_counts(self):
        history = torch.tensor([[[[0, 0], [1, 1]], [[1, 0], [1, 0]]]])
        pick = c.pairs(history)
        edit = c.exchange(history, pick)
        self.assertFalse(c.k.counts(history).equal(c.k.counts(edit)))
        self.assertTrue(
            c.k.features(c.k.counts(history))[1].equal(
                c.k.features(c.k.counts(edit))[1]
            )
        )
        self.assertTrue(c.exchange(edit, pick).equal(history))

    def test_untouched(self):
        x = torch.zeros((2, 3, 2, 2), dtype=torch.long)
        self.assertTrue(c.exchange(x, c.pairs(x)).equal(x))

    def test_no_checks(self):
        with self.assertRaises(ValueError):
            c.plan(c.k.GRID, "Z", 0)

    def test_two(self):
        h = c.k.GRID
        plan = c.plan(h, "F", 2)
        y = c.expect(plan, h, "F")
        torch.testing.assert_close(y[:, 3], h.new_full((3,), 151 / 256))

    def test_cross(self):
        log = torch.zeros((1, 1, 2, 2), dtype=torch.long)
        self.assertAlmostEqual(float(c.compressed(log)), -3 / 32)

    def test_direction(self):
        policy = c.plan(c.k.GRID, "F", 1)
        self.assertEqual(policy.answers[0, 1:3].tolist(), [0, 1])
        self.assertEqual(policy.answers[2, 1:3].tolist(), [1, 0])
