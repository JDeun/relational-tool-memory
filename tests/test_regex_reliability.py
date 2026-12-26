"""Confirm frozen transfer before the findall calls."""

import unittest

import numpy as np
import rtm_regex_reliability as trial
import test_rounding_mixture_audit as audit


class TestTransfer(unittest.TestCase):
    def test_invalid_signatures_block_transfer(self):
        with self.assertRaises(ValueError):
            trial.observations(np.zeros((8, 4)))

    def test_history_probabilities_and_selection(self):
        with (
            np.load(trial.DEST.with_suffix(".npz")) as v,
            np.load(trial.m.DEST.with_suffix(".npz")) as original,
            np.load(trial.regex.DEST.with_suffix(".npz")) as tool,
        ):
            self.assertEqual(v["targets"].shape, (7, 6, 2))
            self.assertEqual(len(set(map(tuple, v["targets"].reshape(-1, 2)))), 42)
            for version, name in enumerate(("x", "badX", "restoredX")):
                x = v[name]
                valid = set(map(tuple, tool["old"]))
                for j in (0, 4):
                    self.assertTrue(
                        set(map(tuple, x[:, :, j : j + 4].reshape(-1, 4))) <= valid
                    )
                np.testing.assert_array_equal(
                    (x[:, :, :4] == x[:, :, 4:8]).all(-1), x[:, :, 8]
                )
                for seed in range(3):
                    theta = original["component"][seed, 1]
                    w = audit._posterior(
                        x[:, :, 8].astype(float),
                        theta[:, :32],
                        original["mixture"][seed, 1],
                    )
                    np.testing.assert_allclose(
                        w, v["posterior"][seed, version], atol=1e-10, rtol=0
                    )
                    np.testing.assert_allclose(
                        w @ theta[:, 32],
                        v["probabilities"][seed, version, 3],
                        atol=1e-10,
                        rtol=0,
                    )
            np.testing.assert_array_equal(v["x"], v["restoredX"])
            p = v["probabilities"]
            costs = v["costs"]
            expected = p[..., None] * costs[0] + (1 - p[..., None]) * costs[1]
            np.testing.assert_array_equal(expected.argmin(-1), v["choices"])
            np.testing.assert_array_equal(p[:, 0], p[:, 2])
            self.assertGreater(len(np.unique(v["choices"][:, 0, 3])), 1)
