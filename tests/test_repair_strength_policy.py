"""Exercise the display-level and request-level transfer separately."""

import unittest

import numpy as np
import rtm_repair_strength_policy as policy
import rtm_repair_strength_run as run
import rtm_repair_strength_score as score
from test_repair_strength_check import synthetic


class Sweep(unittest.TestCase):
    def test_directions(self):
        for x in (np.ones(1), np.arange(5), np.array([1.0, -5.0])):
            w = run.directions(x).numpy()
            np.testing.assert_allclose(
                np.linalg.norm(w[:, 0], axis=1), run.LEVELS, atol=1e-7
            )
            np.testing.assert_array_equal(w[:, 0], -w[:, 1])
        for x in (np.zeros(3), np.ones((2, 3)), np.array([np.nan])):
            with self.assertRaises(ValueError):
                run.directions(x)

    def test_policy_and_ground_truth(self):
        raw, run_data, reference, truth = synthetic()
        x = policy.predict(raw, run_data)
        for k in reference:
            np.testing.assert_allclose(x[k], reference[k], atol=1e-10)
        label = np.empty(48)
        label[truth["pairs"]] = [1, -1]
        prior = np.zeros((2, 6, 48))
        prior[1, 0] = truth["hit"][2, 0]
        for k, name in ((1, "tangent"), (3, "off")):
            prior[1, k] = score.hits(label * x[name])
        result = score.grade(
            x, {"pairs": truth["pairs"], "rate": prior.mean(-1), "hit": prior}
        )
        np.testing.assert_array_equal(result["hit"], truth["hit"])
        np.testing.assert_array_equal(result["rate"], truth["rate"])
        self.assertEqual(result["wins"].shape, (3, 3, 2))

    def test_calibration_only_uses_training_rows(self):
        raw, run_data, reference, _ = synthetic()
        run_data["signed"][48:, 0, 0, 1, 0, 0] += 20
        x = policy.predict(raw, run_data)
        np.testing.assert_allclose(x["center"], reference["center"])
        self.assertFalse(np.allclose(x["score"][1], reference["score"][1]))

    def test_linear_field(self):
        raw, batch, ref, _ = synthetic()
        delta = ref["derivative"][..., None] * np.asarray(run.LEVELS)
        y = np.zeros_like(batch["signed"], dtype=float)
        y[..., 0, 0] = delta
        y[..., 1, 0] = -delta
        batch["signed"] = y
        raw["signed"] = np.stack([y[48:, :, :, 2], y[48:, :, :, 1]], axis=3)
        x = policy.predict(raw, batch)
        self.assertLess(x["ticketError"].max(), 1e-12)
        self.assertLess(x["promptError"].max(), 1e-12)
        for i in range(3):
            np.testing.assert_allclose(x["score"][i, 1], x["tangent"], atol=1e-12)

    def test_invalidate_replay(self):
        raw, batch, *_ = synthetic()
        batch["ordinaryError"][0] = 0.01
        with self.assertRaises(ValueError):
            policy.predict(raw, batch)
        batch["ordinaryError"][0] = 0
        raw["signed"][0, 0, 0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            policy.predict(raw, batch)
