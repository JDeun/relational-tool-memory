"""R2227–2231. Preassigned reviews, the causal reference and two-pass fitting."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_explore_score as score
import torch

trial = score.trial
data = trial.data


class Explore(unittest.TestCase):
    def test_choices_before_replies(self):
        steps = np.arange(8)[None] * 8
        j, lag, wrong = data.schedule(steps, np.array([[0, 255]]))
        self.assertEqual(j[0, 0], j[0, 1])
        self.assertEqual(wrong.tolist(), [[False, True]])
        np.testing.assert_array_equal(lag[0, 0], lag[0, 1])
        self.assertEqual(lag[0, 0, steps[0, j[0, 0]] + 2], 0)
        use = (lag >= 0) & ~wrong[..., None]
        mask = data.sample(use, 3)
        np.testing.assert_array_equal(data.sample(use, 3), mask)
        self.assertEqual(mask.sum(), 3)
        self.assertFalse((mask & ~use).any())

    def test_reference_not_shifted_by_sampling(self):
        x = np.zeros((1, 1, 4, 2, 8))
        x[0, 0, :, 1, 6] = np.arange(4) / 63
        x[0, 0, :, 1, 2] = [0.1, 0.4, 0.2, 0.9]
        use = np.ones((1, 1, 4), bool)
        mask = np.array([[[0, 0, 1, 1]]], bool)
        doc = {
            "x": x,
            "use": use,
            "mask": mask,
            "base": use.astype(float),
            "keep": use.astype(float),
        }
        pairs, selected, _, _ = trial.first_batch(doc)
        np.testing.assert_array_equal(pairs[:, 1, 1, 2], [0.1, 0.1])
        np.testing.assert_array_equal(pairs[:, 0, 1, 2], [0.2, 0.9])
        np.testing.assert_array_equal(selected, mask)

    def test_two_pass_swap(self):
        x = torch.zeros((0, 2, 2, 8), dtype=torch.float64)
        p = torch.zeros((2, 9, 64), dtype=x.dtype)
        y = torch.zeros((2, 64), dtype=x.dtype)
        standard = (x, p.bool(), p, p)
        first = (x, p.bool(), p, torch.ones_like(p))
        with patch.object(
            score.model, "order", return_value=torch.tensor([1, 0, 0, 1])
        ):
            _, loss = trial.base.train(None, standard, y, "constant", first=first)
            _, control = trial.base.train(None, standard, y, "constant")
        np.testing.assert_allclose(loss, [64.0, 64.0, 0.0, 0.0])
        np.testing.assert_array_equal(control, 0.0)

    def test_preserve_all_gates(self):
        rows = {
            k: {p: {"bounds": [0.01, 0.02]} for p in ("all", "returnedRule")}
            for k in score.NAMES[1:]
        }
        rows["none"] = {
            k: {"mean": 0.0} for k in score.asymmetric.prior.previous.PROTECT
        }
        self.assertTrue(all(score.gates(rows).values()))
        for name in score.EXTRA:
            rows[name]["all"]["bounds"][0] = 0.0
            self.assertFalse(score.gates(rows)["wider"])
            rows[name]["all"]["bounds"][0] = 0.01
        rows["originalInternal"]["returnedRule"]["bounds"][0] = 0.0
        self.assertFalse(score.gates(rows)["widerReturn"])
        rows["updateMLP"]["all"]["bounds"][0] = 0.0
        self.assertFalse(score.gates(rows)["paired"])
