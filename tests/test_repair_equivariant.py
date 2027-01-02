"""Synthetic checks for the R6517/18 evidence mask and reversal objective."""

import unittest

import numpy as np
import rtm_repair_equivariant_run as run
import torch


class EvidenceMaskTest(unittest.TestCase):
    def test_channel_sums_decide_the_mask_and_last_three_inputs_survive(self):
        # First two observations favor one common action despite mixed channels.
        # The final row has zero first evidence and must not trigger a strict mask.
        parts = torch.tensor(
            [
                [[0.75, -0.25], [0.25, -0.75]],
                [[-0.25, -0.5], [0.875, -0.125]],
                [[0.75, -0.25], [-0.125, 0.875]],
                [[0.125, -0.875], [-0.75, 0.25]],
                [[0.25, -0.25], [0.125, -0.875]],
            ],
            dtype=torch.float64,
        )
        features = torch.arange(1, 61, dtype=torch.float64).reshape(5, 2, 6)
        base = torch.arange(1, 6, dtype=torch.float64) / 8
        expected = []
        for query, (first, second), margin in zip(features, parts, base, strict=True):
            mean = (first + second) / 2
            interactions = [mean[c] * value for c in range(2) for value in query[c]]
            expected.append([*interactions, *((first - second) / 2), margin])
        expected = torch.tensor(expected, dtype=torch.float32)
        copies = [x.clone() for x in (features, parts, base)]
        plain = run.extended(features, parts, base, False)
        masked = run.extended(features, parts, base, True)
        torch.testing.assert_close(plain, expected, atol=0, rtol=0)
        expected[:2, :12] = 0
        torch.testing.assert_close(masked, expected, atol=0, rtol=0)
        for actual, original in zip((features, parts, base), copies, strict=True):
            self.assertTrue(torch.equal(actual, original))

    def test_broadcast_query_and_simultaneous_reversal(self):
        features = torch.arange(1, 13, dtype=torch.float64).reshape(2, 6)
        parts = torch.tensor(
            [[[0.5, 0.0], [0.0, -0.25]], [[0.25, 0.5], [0.5, 0.25]]],
            dtype=torch.float64,
        )
        base = torch.tensor(-0.75, dtype=torch.float64)
        x = run.extended(features, parts, base, True)
        reverse = run.extended(features, -parts, base, True)
        self.assertEqual(x.shape, (2, 15))
        self.assertEqual(x[0, :12].count_nonzero().item(), 0)
        self.assertEqual(x[1, :12].count_nonzero().item(), 12)
        torch.testing.assert_close(reverse[:, :14], -x[:, :14])
        torch.testing.assert_close(reverse[:, 14], x[:, 14])


class ReversalLossTest(unittest.TestCase):
    def test_pairwise_penalty_and_analytic_gradient(self):
        rng = np.random.default_rng(6513)
        values = rng.normal(size=32)
        targets = np.tile([0.25, 0.6, 0.4, 0.75], 8)
        n = len(values)
        bce = (np.logaddexp(0, values) - targets * values).mean()
        base_gradient = (1 / (1 + np.exp(-values)) - targets) / n
        penalty = 0.0
        gradient = np.zeros(n)
        # Count each unordered pair once. No pair crosses a ticket boundary.
        for start in range(0, n, 4):
            for left, right in ((start, start + 3), (start + 1, start + 2)):
                total = values[left] + values[right]
                penalty += total**2 / (4 * n)
                gradient[left] = gradient[right] = total / (2 * n)
        for enabled in (False, True):
            with self.subTest(penalize=enabled):
                scores = torch.tensor(values, requires_grad=True)
                loss = run.objective(scores, torch.tensor(targets), enabled)
                loss.backward()
                self.assertAlmostEqual(loss.item(), bce + enabled * penalty, places=12)
                np.testing.assert_allclose(
                    scores.grad.numpy(),
                    base_gradient + enabled * gradient,
                    atol=1e-14,
                    rtol=0,
                )

    def test_odd_blocks_pay_nothing_and_have_no_additional_gradient(self):
        x = torch.tensor([1.0, 3, -3, -1, 7, -2, 2, -7], requires_grad=True)
        y = torch.full_like(x, 0.5)
        extra = run.objective(x, y, True) - run.objective(x, y, False)
        extra.backward()
        self.assertEqual(extra.item(), 0)
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))


class TrainingBlocksTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.repeat([5, 9], 4)
        self.reverse = np.array([3, 5, 4, 0, 2, 1])
        self.ids = np.array(
            [[0, 1], [0, 5], [3, 1], [3, 5], [4, 0], [4, 3], [2, 0], [2, 3]]
        )
        self.target = np.array([0.9, 0.9, 0.1, 0.1, 0.2, 0.8, 0.2, 0.8])

    def check(self):
        run.check_blocks(self.rows, self.ids, self.reverse, self.target)

    def test_valid_both_topic_orders(self):
        self.check()

    def test_reject_cross_ticket_group(self):
        self.rows[3] = 9
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_swapped_single_flips_despite_full_reversal(self):
        self.ids[[1, 2]] = self.ids[[2, 1]]
        with self.assertRaises(AssertionError):
            self.check()

    def test_reject_wrong_reverse_id(self):
        self.ids[7, 1] = 0
        with self.assertRaises(AssertionError):
            self.check()

    def test_reject_targets_with_correct_mean_but_wrong_pairing(self):
        self.target[[1, 3]] = self.target[[3, 1]]
        with self.assertRaises(AssertionError):
            self.check()


if __name__ == "__main__":
    unittest.main()
