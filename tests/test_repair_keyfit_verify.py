"""Synthetic holdout, rotation and score checks for the SVD audit."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_keyfit_verify as audit


def example():
    rng = np.random.default_rng(606)
    old_group = rng.permutation(48) // 4
    display = {"family": old_group // 2, "language": old_group % 2}
    new = rng.permutation(48) // 4
    idx = np.stack([np.flatnonzero(old_group == k) for k in new])
    data = {
        "p": rng.random((2, 48)),
        "history": rng.uniform(-0.5, 0.5, size=(*audit.SHAPE, 2, 2)),
        "index": idx,
    }
    data["history"][3] = 0

    def packet(heads, width):
        return {
            "query": rng.normal(size=(96, heads, width)).astype(np.float32),
            "oldQuery": rng.normal(size=(96, heads, width)).astype(np.float32),
            "r": rng.random((96, heads)),
        }

    runs = [packet(3, 4), packet(7, 6)]
    edge = rng.uniform(-1, 1, (48, 2, 16))
    return data, display, runs, edge


class KeyFitTest(unittest.TestCase):
    def test_matches_dual_and_grades(self):
        data, display, runs, edge = example()
        policy = audit.src.train(display, data, runs)
        path = 0.61375 + 0.21375 * policy["choice"] * edge[:, None]
        records = {
            6773: display,
            6817: data,
            6818: runs[0],
            6819: runs[1],
            6820: {"edge": edge},
            6824: policy,
            6825: {"path": path},
        }
        with (
            patch.object(audit.io, "load", side_effect=lambda path, key: records[key]),
            patch.object(audit, "PINS", {k: k for k in records}),
        ):
            meta, result = audit.report()
        self.assertEqual(meta["run"], 6826)
        self.assertTrue(result["passed"])
        self.assertLess(result["maxError"], 1e-12)
        np.testing.assert_array_equal(policy["choice"][:, :, 3], 0)
        self.assertGreater(abs(policy["z"] - policy["zRot"]).max(), 1e-3)
        policy["rotWeight"][0, 0] = np.roll(policy["rotWeight"][0, 0], 1)
        with self.assertRaises(AssertionError):
            audit.verify(data, display, runs, policy, path, edge)

    def test_exclusion_and_pointwise_application(self):
        data, display, runs, _ = example()
        f, l = display["family"], display["language"]
        idx = data["index"]
        r = runs[0]
        p = data["p"][0]
        family = f[idx[0, 0]]
        selected = f[idx[:, 0]] == family

        def fit():
            return audit.ridge(r["oldQuery"], r["query"], p, idx, f, l)

        z = fit()
        p[f == family] = 0.0
        revised = fit()
        np.testing.assert_array_equal(z[:, selected], revised[:, selected])
        self.assertGreater(abs(z[:, ~selected] - revised[:, ~selected]).max(), 1e-4)
        _, _, prob, _, _ = audit.probabilities(r, p, idx, f, l)
        np.testing.assert_array_equal(prob[:2, selected], 0)
        r["query"][:2] *= -2
        np.testing.assert_array_equal(fit()[:, 1:], revised[:, 1:])

    def test_bad_keys_and_nonfinite(self):
        data, display, runs, edge = example()
        policy = audit.src.train(display, data, runs)
        path = 0.61375 + 0.21375 * policy["choice"] * edge[:, None]
        rows = data["index"]
        rows[0, 1] = rows[0, 0]
        with self.assertRaises(AssertionError):
            audit.verify(data, display, runs, policy, path, edge)
        data, display, runs, edge = example()
        runs[0]["query"][1, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            audit.verify(data, display, runs, policy, path, edge)

    def test_choices_and_path_must_match(self):
        data, display, runs, edge = example()
        policy = audit.src.train(display, data, runs)
        path = 0.61375 + 0.21375 * policy["choice"] * edge[:, None]
        policy["choice"][1, 2, 3, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            audit.verify(data, display, runs, policy, path, edge)
        policy["choice"][1, 2, 3, 0, 0, 0] = 0
        path[0, 5, 0, 1, 0, 3] += 1e-5
        with self.assertRaises(AssertionError):
            audit.verify(data, display, runs, policy, path, edge)
