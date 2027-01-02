"""Synthetic signed responses and paired source decisions for R7508."""

import unittest

import numpy as np
import rtm_repair_memobranch_recount as check


def _panel():
    votes = np.zeros((2, 32, 2, 2, 2, 2, 2, 16), dtype=np.int8)
    gates = np.zeros((2, 32, 2, 2, 2, 4), dtype=bool)
    return {"votes": votes, "paths": votes.copy(), "gates": gates}


class BranchRecount(unittest.TestCase):
    def test_utility_and_ungated_diagnostics(self):
        z = _panel()
        same = np.eye(2, dtype=bool)[:, :, None, None]
        truth = np.where(same, np.array([1, -1]), np.array([[1], [-1]]))
        z["votes"][..., 0] = truth
        z["votes"][1, :, 1, ..., 0] = 0
        z["paths"][..., 0] = [1, -1]
        z["paths"][..., 2] = [-1, 1]
        r = check.recount(z)
        np.testing.assert_array_equal(r["accuracy"][:, 0], [1, 0.75])
        np.testing.assert_array_equal(r["accuracy"][:, 1:], 0.5)
        np.testing.assert_array_equal(r["language"][1, :, 0], [1, 0.5])
        np.testing.assert_array_equal(r["function"][:, 0], 1)
        np.testing.assert_array_equal(r["function"][:, 2], 0)
        np.testing.assert_array_equal(r["different"], [512, 512])
        np.testing.assert_array_equal(r["adjusted"], 16 * 2 / 65536)
        np.testing.assert_array_equal(r["unique"], [True, False])
        np.testing.assert_array_equal(r["both"], 0)

    def test_cluster_cancellation_and_holm(self):
        points = np.full((2, 32, 16), 1, dtype=np.int16)
        points[0, :8, 1] = 0
        points[0, :9, 2] = 2
        points[0, :16, 3] = 0
        points[0, 16:, 3] = 2
        adjusted = check._adjusted(points)
        # Eight and nine nonzero styles. Exactly two all-equal signs reach
        # each observed magnitude. The third contrast cancels within style.
        np.testing.assert_array_equal(adjusted[0, :2], [15 * 2 / 256, 16 * 2 / 512])
        np.testing.assert_array_equal(adjusted[0, 2:], 1)
        np.testing.assert_array_equal(adjusted[1], 1)

    def test_source_thresholds(self):
        z = _panel()
        gates = z["gates"]
        for model, lang, item, k in np.ndindex(2, 2, 32, 2):
            n = item * 2 + k
            if n < (39, 45)[lang]:
                gates[model, item, lang, k, k, 0] = True
            if n < (38 + model, 39)[lang]:
                gates[model, item, lang, k, k, 1] = True
        r = check.recount(z)
        np.testing.assert_array_equal(r["both"][:, 0], 84 / 128)
        np.testing.assert_array_equal(r["bothLanguage"][0, :, 0], [39 / 64, 45 / 64])
        np.testing.assert_array_equal(r["sourceValid"], [True, False])
        gates[0, 0, 0, 1, 0, 0] = True
        gates[0, 31, 1, 1, 1, 0] = True
        self.assertFalse(check._sources(gates)["sourceValid"][0])

    def test_invalid_input(self):
        z = _panel()
        z["paths"].flat[0] = 2
        with self.assertRaises(ValueError):
            check.recount(z)
        with self.assertRaises(ValueError):
            check._sources(z["gates"][..., :3])
