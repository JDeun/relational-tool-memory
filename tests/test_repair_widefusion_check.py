"""Hand-computed paired projections and independent score combinations."""

import unittest

import numpy as np
from rtm_repair_widefusion_check import extra


class ExtraReaders(unittest.TestCase):
    def setUp(self):
        # The signed support centers are 1.5, -1.5, -0.5 and 0.5.
        past = np.array([2.0, 1.0, -2.0, -1.0])
        self.query = np.array([0.375, 0.25, -0.125, -0.25])
        order = np.repeat(np.arange(64).reshape(16, 4), 8, axis=0)
        self.data = {
            "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
            "index": np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0),
            "order": order,
            "receipt": np.tile([1, 1, -1, -1], 16),
            "gram": np.tile(np.outer(past, past), (16, 4, 1, 1)),
            "cross": np.tile(np.outer(self.query, past), (128, 1, 1)),
            "beta": np.linspace(-0.9, 1.3, 20),
        }
        hidden = np.empty((128, 2, 5, 2), np.float32)
        hidden[:, :, :4] = [[1, 0], [0, 1], [-1, 0], [0, -1]]
        hidden[:, :, 4] = [[3, 4], [12, 5]]
        lbl = np.zeros((20, 128, 2, 4), np.int8)
        lbl[7:11, :, 0] = np.array(
            [[1, 1, -1, -1], [-1, -1, 1, 1], [-1, 1, 1, -1], [1, -1, -1, 1]]
        )[:, None]
        lbl[7:11, :, 1] = -lbl[7:11, :, 0]
        self.off = np.linspace(-9, 9, 128)
        logits = np.zeros((20, 128, 2, 2))
        logits[0] = [[2, 3], [-1, 0]]
        logits[0, :, 1, 0] -= self.off
        self.raw = {"hidden": hidden, "labels": lbl, "logits": logits}

    def test_analytic_scores_and_all_reader_indices(self):
        e, u, drop, bank = extra(self.data, self.raw)
        self.assertEqual(bank.shape, (4, 19, 128))
        self.assertEqual(bank.dtype, np.int8)
        for x in (e, u, drop):
            self.assertEqual(x.shape, (4, 128))
            self.assertEqual(x.dtype, np.float64)
        for state, center in enumerate((1.5, -1.5, -0.5, 0.5)):
            x = self.query / center
            expected_u = x.mean()
            same = 1 if state < 2 else -1
            # Both held-out signs agree. Their clipped margins are 1 and 1/2.
            terms = np.r_[x, np.sign(x), same * x, 0.75 * same * x]
            expected_drop = 2 / (1 + np.exp(-terms @ self.data["beta"][:16])) - 1
            expected_e = (
                (0.7 + 17 / 26) / 2 * (1 - abs(expected_u)) * (1, -1, 0, 0)[state]
            )
            for values, expected in (
                (e, expected_e),
                (u, expected_u),
                (drop, expected_drop),
            ):
                np.testing.assert_allclose(values[state], expected, rtol=0, atol=1e-14)
            plus = expected_u + expected_e
            for i, off in enumerate(self.off):
                scores = [expected_e, plus] + [None] * 12 + [expected_drop] + [None] * 4
                for j, gain in enumerate((1, 4, 16, 64)):
                    scores[2 + j] = off + gain * expected_e
                    scores[6 + j] = off + gain * plus
                    scores[10 + j] = off + 4 * expected_u + gain * expected_e
                    scores[15 + j] = off + gain * expected_drop
                votes = [0 if abs(s) <= 1e-12 else int(np.sign(s)) for s in scores]
                self.assertEqual(bank[state, :, i].tolist(), votes)

    def test_dropped_terms_and_thresholds(self):
        self.data["beta"][:16] = 0
        self.data["beta"][16:] = 1000
        self.raw["logits"][0] = 0
        self.raw["logits"][0, :4, 0, 0] = [1e-12, -1e-12, 1.1e-12, -1.1e-12]
        _, _, drop, bank = extra(self.data, self.raw)
        np.testing.assert_array_equal(drop, 0)
        np.testing.assert_array_equal(bank[:, 14], 0)
        for j, vote in enumerate((0, 0, 1, -1)):
            np.testing.assert_array_equal(bank[:, 15:, j], vote)

    def test_unseen_outcomes_have_no_effect(self):
        expected = extra(self.data, self.raw)
        self.data["index"][:, 2] ^= 1
        self.raw["logits"][1:] += 7
        for a, b in zip(extra(self.data, self.raw), expected, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            extra(self.data | {"beta": np.zeros(16)}, self.raw)
        with self.assertRaises(ValueError):
            extra(self.data, self.raw | {"logits": self.raw["logits"][:1]})
        self.raw["labels"][7:11] *= -1
        with self.assertRaises(ValueError):
            extra(self.data, self.raw)
