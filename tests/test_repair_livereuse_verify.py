"""Synthetic feedback streams with conflicting, missing and shared evidence."""

import unittest

import numpy as np
import rtm_repair_livereuse_score as scorer
import rtm_repair_livereuse_verify as audit


class LiveFeedbackAudit(unittest.TestCase):
    def setUp(self):
        # Interleave groups. Both initial requests are English, followed by
        # alternating language blocks with both target operations represented.
        group = np.tile(np.arange(8), 32)
        self.rank = np.repeat(np.arange(32), 8)
        self.index = np.column_stack(
            [group, self.rank // 2 % 2, self.rank % 2, self.rank // 4]
        )
        self.truth = 1 - 2 * self.index[:, 2]
        rows = np.arange(256).reshape(32, 8).T
        self.first = rows[:, :2]
        live = np.stack([self.truth, -self.truth])
        self.stream = {"position": self.rank, "liveChoice": live}
        self.policy = {
            "rows": rows,
            "live": live[:, self.first],
            "rule": audit.src.rules(),
            "calls": np.full(3, 2),
        }
        self.choice = np.zeros((2, 4, 15, 256), dtype=np.int8)
        self.previous = {"rate": np.full((2, 5, 5, 5, 2, 15, 256), 0.5)}

    def rates(self):
        return audit.rates(self.choice, self.index, self.rank, self.first)

    def test_rule_and_early_observations(self):
        table = audit.rules()
        np.testing.assert_array_equal(table[0, 0], [-1, -1, -1])
        np.testing.assert_array_equal(table[0, 1], [1, -1, -1])
        np.testing.assert_array_equal(table[1, 1], [1, 1, 0])
        np.testing.assert_array_equal(table[2, 0], [1, 1, 0])
        rank, first = audit.replay(self.index, self.stream, self.policy)
        np.testing.assert_array_equal(rank, self.rank)
        np.testing.assert_array_equal(first, self.first)
        for key in ("position", "liveChoice", "live", "rule", "calls", "rows"):
            bank = self.policy if key in self.policy else self.stream
            bank[key].flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.replay(self.index, self.stream, self.policy)
            bank[key].flat[0] -= 1

    def test_two_independent_probe_errors(self):
        self.choice[:, :, 9] = self.truth
        rates = self.rates()
        for j, p in enumerate((0, 0.1, 0.3, 0.5, 1)):
            # An accurate role reader reverses a correct prior only after
            # two bad replies and a bad prior only after two good replies.
            keep = 0.86 * (1 - p**2) + 0.14 * (1 - p) ** 2
            np.testing.assert_allclose(rates[:, j][..., self.rank < 2], 1 - p)
            np.testing.assert_allclose(rates[:, j, :2, :, 9, 16:], keep)
            np.testing.assert_allclose(rates[:, j, 2, :, 9, 16:], 1 - p)
            np.testing.assert_allclose(rates[:, j, :, :, 0, 16:], 0.5)

    def test_majority_and_tied_bypass(self):
        self.choice[:, :, 3] = -self.truth
        self.choice[:, :, 9] = self.truth
        self.choice[:, :, 9, :8] = 0
        rate = self.rates()
        np.testing.assert_allclose(rate[:, 0, 0, :, 9, 16:], 0.86)
        np.testing.assert_allclose(rate[:, 0, 1:, :, 9, 16:], 1)
        # Two abstentions leave the first two strategies unchanged. Bypass
        # switches to a wrong role reader while retaining the original map.
        np.testing.assert_allclose(rate[:, :, :2, :, 5, 16:], 0.5)
        np.testing.assert_allclose(rate[:, :, 2, :, 5, 16:], 0.14)

    def test_shared_and_independent_errors(self):
        for i, sign in enumerate((1, -1, -1, 1)):
            self.choice[:, i, 9] = sign * self.truth
        rate = self.rates()
        np.testing.assert_allclose(rate[0, 0, :, :, 9], 1)
        np.testing.assert_allclose(rate[1, 0, :, :, 9][..., self.index[:, 1] == 1], 0.5)
        np.testing.assert_allclose(rate[1, 0, :, :, 9][..., self.index[:, 1] == 0], 1)

    def test_random_control_and_prefixes(self):
        baseline = self.previous["rate"][0, 1, 0]
        baseline[4, :, 14] = 0.8
        baseline[0, :, 9] = 0.75
        baseline[3, :, 9] = 0.57
        result = audit.expected(
            self.choice, self.index, self.rank, self.first, self.previous
        )
        np.testing.assert_allclose(
            result["mean"][:, 0, 0, 0, 0, 9], 0.5 + 1 / np.array([4, 8, 16, 32])
        )
        want = [0.53125 - 0.57, 0.75 - 0.53125, 0.75 - 0.8125]
        np.testing.assert_allclose(result["delta"], np.tile(want, (2, 1)))
        np.testing.assert_allclose(result["leave"], np.tile(want, (8, 2, 1)))

    def test_end_to_end_with_random_votes(self):
        rng = np.random.default_rng(451)
        votes = rng.integers(-1, 2, self.choice.shape)
        self.index[:, 1] = rng.integers(0, 2, 256)
        rate, modes = scorer.evaluate(self.policy, votes, self.index)
        np.testing.assert_allclose(modes.sum(-1), 1, atol=1e-12, rtol=0)
        score = scorer.compare(
            rate, self.previous["rate"], self.index, self.rank, np.ones(2, bool)
        )
        score["rate"] = rate
        for lang in (0, 1):
            np.testing.assert_allclose(
                score["language"][lang], rate[..., self.index[:, 1] == lang].mean(-1)
            )

        def run():
            return audit.verify(
                {"index": self.index},
                {"choice": votes},
                self.stream,
                self.previous,
                self.policy,
                score,
            )

        result = run()
        self.assertEqual(result["checked"], 230400)
        self.assertEqual(result["means"], 3600)
        self.assertLess(result["maxError"], 1e-12)
        for key in ("rate", "mean", "delta", "leave"):
            score[key].flat[0] += 0.01
            with self.subTest(key=key), self.assertRaises(ValueError):
                run()
            score[key].flat[0] -= 0.01
