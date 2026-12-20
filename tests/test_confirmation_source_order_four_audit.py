import unittest

import numpy as np
from rtm_carry_online_budget_confirmation_source_order_four_audit import audit


class OrderFourAudit(unittest.TestCase):
    def setUp(self):
        x, y = (0, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 1)
        self.old = np.array([x, x, y, y, x])
        self.new = np.zeros(6, dtype=int)
        self.skip = (-1, -1)
        self.link = np.array([[0.2, 0.8], [0.75, 0.25]])

    def test_both_replies_and_scalar_output(self):
        for observed, chance in [(0, 1.0), (1, 1 / 6)]:
            before, after = audit(self.old, self.new, self.link, (1, 5), observed)
            self.assertEqual(before.shape, (2,))
            self.assertEqual(after.shape, (2,))
            self.assertEqual(before.dtype, np.float64)
            self.assertEqual(after.dtype, np.float64)
            np.testing.assert_allclose(before, self.link[1] / 2)
            np.testing.assert_allclose(after, self.link[1] * chance)

    def test_tied_peers_and_first_bit(self):
        link = np.array([[0.5, 0.5], [1.0, 0.0]])
        current = np.ones(6, dtype=int)
        for reply, chance in [(1, 1.0), (0, 1 / 3)]:
            before, after = audit(self.old, current, link, (0, 0), reply)
            np.testing.assert_allclose(before, [0.5, 0.0])
            np.testing.assert_allclose(after, [chance, 0.0])
        for action in [(1, 0), (0, 1), (0, 4), self.skip]:
            with self.assertRaises(ValueError):
                audit(self.old, current, link, action, 1)

    def test_unchanged_reference(self):
        links = np.array([np.eye(2), self.link, np.full((2, 2), 0.5)])
        predictions = audit(self.old, self.old[0], links, [self.skip] * 3, [-1] * 3)
        for pred in predictions:
            np.testing.assert_array_equal(pred, np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            audit(self.old, self.old[0], self.link, (1, 4), 0)

    def test_exact_price_tie_skips(self):
        # With uniform target links the gain is p / (8*(2-p)).
        for p in [24 / 37, 24 / 37 - 1e-8]:
            link = np.array([[p, 1 - p], [0.5, 0.5]])
            before, after = audit(self.old, self.new, link, self.skip, -1)
            np.testing.assert_allclose(before, [0.25, 0.25])
            np.testing.assert_array_equal(after, before)
            with self.assertRaises(ValueError):
                audit(self.old, self.new, link, (0, 4), 0)
        p = 24 / 37 + 1e-8
        link = np.array([[p, 1 - p], [0.5, 0.5]])
        audit(self.old, self.new, link, (0, 4), 0)
        with self.assertRaises(ValueError):
            audit(self.old, self.new, link, self.skip, -1)

    def test_batch_matches_scalar_and_closed_form(self):
        rng = np.random.default_rng(5710)
        links = rng.random((256, 2, 2))
        links /= links.sum(axis=2, keepdims=True)
        links[:4] = np.array(
            [np.eye(2), self.link, 1 - np.eye(2), np.full((2, 2), 0.5)]
        )
        peer = links[:, 0].argmax(axis=1)
        p = links[:, 0].max(axis=1)
        u = links[:, 1]
        call = 0.5 * (u**2).mean(axis=1) * p / (2 - p) > 0.06
        actions = np.column_stack((peer, 4 + peer))
        actions[~call] = -1
        replies = np.where(call, rng.integers(0, 2, len(links)), -1)
        chance = np.where(call, np.where(replies == 0, 1, (1 - p) / (2 - p)), 0.5)
        before, after = audit(self.old, self.new, links, actions, replies)
        np.testing.assert_allclose(before, u / 2, atol=1e-14, rtol=0)
        np.testing.assert_allclose(after, chance[:, None] * u, atol=1e-14, rtol=0)
        for i in range(12):
            result = audit(self.old, self.new, links[i], tuple(actions[i]), replies[i])
            np.testing.assert_allclose(
                result, [before[i], after[i]], atol=1e-14, rtol=0
            )
        one = audit(self.old, self.new, links[:1], actions[:1], replies[:1])
        self.assertEqual(one[0].shape, (1, 2))
        np.testing.assert_allclose(one, [before[:1], after[:1]])

    def test_reject_one_bad_method(self):
        links = np.array([self.link, np.full((2, 2), 0.5)])
        for actions, replies in [
            ([(0, 4), self.skip], [0, -1]),
            ([(1, 5), self.skip], [-1, -1]),
            ([(1, 5), self.skip], [2, -1]),
            ([(1, 5), self.skip], [0, 1]),
            ([(1, 5), (0, 4)], [0, 0]),
            ([(1, 5), self.skip], [0]),
            ((1, 5), [0, -1]),
            ([(1.0, 5.0), self.skip], [0, -1]),
        ]:
            with self.assertRaises(ValueError):
                audit(self.old, self.new, links, actions, replies)

    def test_invalid_laws_or_order_shapes(self):
        for old, current, link in [
            (self.old[:, :3], self.new, self.link),
            (self.old * 2, self.new, self.link),
            (self.old, self.new[:-1], self.link),
            (self.old, self.old[2], self.link),
            (self.old, self.new, self.link[0]),
            (self.old, self.new, self.link * 0.9),
            (self.old, self.new, [[0.2, 0.8], [np.nan, 0.5]]),
            (self.old, self.new, [[0.2, 0.8], [-0.2, 1.2]]),
        ]:
            with self.assertRaises(ValueError):
                audit(old, current, link, (1, 5), 0)
