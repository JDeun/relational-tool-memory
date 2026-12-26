"""Synthetic requests for the counterfactual source-binding verifier."""

import unittest

import numpy as np
import rtm_repair_memoswap_verify as audit


def _fixture():
    name = np.array([-1.0, 1.0])
    hidden = np.empty((2, 32, 4, 2, 2, 2))
    hidden[:] = -name
    hidden[:, 1::4] = name
    old = {"hidden": hidden, "char": np.tile(name, (4, 2, 1))}
    raw = []
    for m, model in enumerate(("qwen", "gemma")):
        # Model 0 reports the requested name. Model 1 follows the moved source.
        weight = np.zeros(2 + m)
        weight[m] = 1
        old[model + "Weight"] = weight
        h = np.zeros((512, 2 + m))
        h[:, m] = np.tile(np.repeat(name, 2), 128) * (1 - 2 * m)
        h[:, -1] = np.tile([3.0, -3.0], 256)
        ask = np.zeros((4, 2, 2, 2, 2))
        ask[..., 0, 0] = 1
        ask[..., 1, 0] = 1 - name
        raw.append({"h": h, "ask": ask})
    return old, raw


class MemoSwapVerify(unittest.TestCase):
    def test_name_versus_source(self):
        z = audit.decisions(*_fixture())
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["byLanguage"][:, 0], 1)
        np.testing.assert_array_equal(
            y["byLanguage"][:, 1, 0], [[0, 0, 1, 1], [1, 0, 0, 1]]
        )
        np.testing.assert_array_equal(
            y["byLanguage"][:, 1, 1], y["byLanguage"][:, 1, 0]
        )
        np.testing.assert_array_equal(y["both"], [[0, 0, 1, 1], [1, 0, 0, 1]])
        np.testing.assert_array_equal(y["passed"], y["both"] == 1)

    def test_ties_and_one_display_change(self):
        old, raw = _fixture()
        old["hidden"][0, 1, 2, 1, 0, 1] = 1e-10
        old["char"][2, 1, 1] = 1e-10
        raw[0]["ask"][2, 1, 1] = [[0, 0], [0, 1e-12]]
        # A single changed display reverses the paired average for one request.
        flat = np.ravel_multi_index((0, 2, 1, 0, 1, 1), (8, 4, 2, 2, 2, 2))
        raw[0]["h"][flat, 0] = -3.0
        z = audit.decisions(old, raw)["gates"]
        np.testing.assert_array_equal(z[0, 0, 0, 2, 1, 0, 1], [0, 0, 0, 0])
        np.testing.assert_array_equal(z[0, 1, 0, 2, 1, 0, 1], [0, 0, 1, 1])
        np.testing.assert_array_equal(z[0, 1, 0, 2, 1, 1, 1], [1, 0, 0, 1])
        np.testing.assert_array_equal(z[1, 1, 0, 2, 1, 0, 1], [0, 0, 1, 0])

    def test_overlap_and_language_requirements(self):
        gates = np.empty((2, 2, 8, 4, 2, 2, 2, 4), dtype=bool)
        gates[:, 0] = np.array([False, True])[:, None]
        gates[:, 1] = ~gates[:, 0]
        # Identical marginal error rates, but disjoint errors only in method 0.
        for mapping in (0, 1):
            gates[:, mapping, 2 * mapping : 2 * mapping + 2, ..., 0] ^= True
            gates[:, mapping, :2, ..., 1] ^= True
        # Only one language under one header fails in method 2.
        gates[1, 1, :3, :, 1, :, :, 2] ^= True
        y = audit.rebuild({"gates": gates})
        np.testing.assert_array_equal(y["byLanguage"][..., :2], 0.75)
        np.testing.assert_array_equal(y["both"][0], [0.5, 0.75, 1, 1])
        np.testing.assert_array_equal(y["both"][1], [0.5, 0.75, 0.8125, 1])
        np.testing.assert_array_equal(y["byLanguage"][1, :, :, 2], [[1, 1], [1, 0.625]])
        np.testing.assert_array_equal(y["passed"], [[0, 1, 1, 1], [0, 1, 0, 1]])

    def test_invalid_captures(self):
        old, raw = _fixture()
        raw[0]["h"][:2] = 0.0
        with self.assertRaises(ValueError):
            audit.decisions(old, raw)
        old, raw = _fixture()
        raw[1]["ask"][0, 1, 0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(old, raw)
        with self.assertRaises(ValueError):
            audit.rebuild({"gates": np.zeros((2, 2, 8, 4, 2, 2, 2, 4), dtype=np.int8)})


if __name__ == "__main__":
    unittest.main()
