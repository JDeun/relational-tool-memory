"""Synthetic blind support histories and exact checks for R6865."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_poolrisk_verify as audit


class BlindRisk(unittest.TestCase):
    def test_shuffled_panel_alignment_and_corrupt_receipts(self):
        import rtm_repair_poolrisk_design as plan
        import rtm_repair_poolrisk_policy as policy

        rng = np.random.default_rng(981)
        data = {
            "history": rng.integers(4, size=(2, 256, 24, 24), dtype=np.uint8),
            "ticket": rng.integers(48, size=(2, 256, 8)),
            "family": np.tile(np.repeat(np.arange(6), 4), (2, 256, 1)),
        }
        probability = rng.random((2, 6, 48))
        p, q = plan.laws(data["history"])
        design = {"p": p, "q": q, **plan.design(p[..., :16, :], q[..., :16, :])}
        current = rng.integers(2, size=(2, 256, 1, 16, 2), dtype=np.int8)
        receipt = np.where(design["select"], current, -1).astype(np.int8)
        answers = policy.predict(data, design, receipt, probability)
        broken = receipt.copy()
        i, j = np.indices((2, 256))
        first = (receipt[:, :, 0, :, 0] >= 0).argmax(-1)
        broken[i, j, 0, first, 0] ^= 1
        wrong = policy.predict(data, design, broken, probability)
        answers.update(
            errorRow=first,
            wrongRho=wrong["rho"][..., 0],
            wrongAnswers=wrong["answers"][:, :, :, 0],
            restored=np.asarray(True),
        )
        result = audit.verify(data, design, answers, probability)
        self.assertTrue(result["passed"])
        self.assertLessEqual(result["maxError"], 1e-12)
        np.testing.assert_array_equal(
            result["checked"], [49152, 24576, 1536, 8192, 131072]
        )
        swapped = {**answers, "answers": answers["answers"].swapaxes(3, 4)}
        with self.assertRaisesRegex(ValueError, "answers"):
            audit.verify(data, design, swapped, probability)
        wrong_receipt = receipt.copy()
        wrong_receipt[0, 0, 1, 8, 0] = 0
        with self.assertRaisesRegex(ValueError, "unpurchased"):
            audit.verify(
                data, design, {**answers, "receipt": wrong_receipt}, probability
            )
        answers["rho"][1, 13, 0] += 1e-7
        with self.assertRaisesRegex(ValueError, "Posterior"):
            audit.verify(data, design, answers, probability)

    def test_exact_small_posterior_with_missing_and_unbought_bits(self):
        p = np.array([[70, 14, 14, 6], [6, 6, 2, 90], [2, 2, 2, 98]])
        q = np.array([[14, 38, 38, 14], [4, 48, 48, 4], [2, 50, 50, 2]])
        receipt = np.array([[[0, 1], [-1, 1], [-1, -1]], [[-1, -1]] * 3])
        # The first two observed events have masses 14 and 96, changing
        # to 38 and 52. The third observation is entirely missing.
        grid = [Fraction(2 * k + 1, 66) for k in range(33)]
        likelihood = [(14 + 24 * r) * (96 - 44 * r) for r in grid]
        weighted = sum(r * w for r, w in zip(grid, likelihood, strict=True))
        expected = float(weighted / sum(likelihood))
        np.testing.assert_array_equal(audit.posterior(p, q, receipt), [expected, 0.5])

    def test_tied_top_eight_and_wide_marginal(self):
        p = np.full((16, 4), 26)
        q = p.copy()
        p[15] = [50, 2, 50, 2]
        buy = audit.purchases(p, q)
        np.testing.assert_array_equal(np.flatnonzero(buy[0, :, 0]), [*range(7), 15])
        np.testing.assert_array_equal(np.flatnonzero(buy[1, :, 1]), np.arange(8))
        np.testing.assert_array_equal(buy[2, :, 1], np.arange(16) == 15)
        np.testing.assert_array_equal(buy.sum((1, 2)), [16, 16, 16])

    def test_all_held_out_axes_and_conditional_ties(self):
        p = np.full((2, 256, 8, 4), 26)
        p[1, 17, 6] = [6, 50, 46, 2]
        q = np.full_like(p, 26)
        q[1, 17, 6] = [48, 4, 4, 48]
        ticket = np.zeros((2, 256, 8), int)
        ticket[1, 17, 6] = 41
        prob = np.zeros((2, 6, 48))
        prob[:, 0, 41] = [0.5 - 5e-13, 0.5 - 2e-12]
        rho = np.zeros((2, 256, 3))
        rho[1, 17, :] = [1, 0.5, 0]
        probe, answers = audit.forecasts(p, q, ticket, prob, rho)
        np.testing.assert_array_equal(probe[1, 17, :, 6], [0, 1])
        self.assertEqual((probe == 0).sum(), 1)
        for model in range(2):
            for k, r in enumerate([1, 0.5, 0, 0, 0.25, 0.5, 0.75, 1]):
                raw = (1 - r) * p[1, 17, 6] + r * q[1, 17, 6]
                table = raw.reshape(2, 2)
                if model == 1:
                    table = table.T
                np.testing.assert_array_equal(
                    answers[1, 17, model, k, 6], table.argmax(1)
                )
        answers[1, 17, :, :, 6] = 0
        self.assertFalse(answers.any())

    def test_malformed_history_and_negative_prompt_indices(self):
        h = np.zeros((2, 256, 24, 24), np.uint8)
        p, q = audit.laws(h)
        np.testing.assert_array_equal(p[0, 0, 0], [98, 2, 2, 2])
        np.testing.assert_array_equal(q[0, 0, 0], [2, 50, 50, 2])
        h.flat[-1] = 4
        with self.assertRaises(ValueError):
            audit.laws(h)
        with self.assertRaises(ValueError):
            audit.forecasts(
                p[..., 16:, :],
                q[..., 16:, :],
                np.full((2, 256, 8), -1),
                np.ones((2, 6, 48)),
                np.zeros((2, 256, 3)),
            )
