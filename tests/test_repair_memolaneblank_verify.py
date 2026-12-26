"""Synthetic paired outcomes for the R8040 placeholder audit."""

import unittest

import numpy as np
from rtm_repair_memolaneblank_verify import verify
from test_repair_memolane_verify import fixture


def example():
    d, raw, _ = fixture()
    d["left"] = np.full(32, "receipt")
    d["right"] = np.full((32, 2), "<lane> <amount>")
    correct = raw["suffix"][0, :, :, 0]
    suffix = np.full_like(raw["suffix"], "invalid")
    checks = np.zeros((*suffix.shape, 3), dtype=bool)
    for arm, count in enumerate((0, 17, 16)):
        suffix[:, :count, :, arm] = correct[:count]
        checks[:, :count, :, arm] = True
    contrast = np.full((2, 16, 2, 3), 0.1)
    contrast[:, 12:, 1, 2] = 0.001
    y = {"suffix": suffix, "contrast": contrast, "restore": np.full((2, 32, 2), 0.003)}

    # Both examples outperform the current blank and text arms. The harder
    # slot baseline switches between examples across tasks for the first model.
    previous = np.zeros((2, 2, 3, 2), dtype=int)
    previous[:, :, 0] = (2, 3)
    previous[:, :, 1] = (20, 19)
    previous[:, :, 2] = [[[12, 11], [11, 12]], [[12, 13], [11, 12]]]
    old = []
    for version in range(2):
        prior = np.zeros_like(checks)
        for m, task, arm in np.ndindex(2, 2, 3):
            prior[m, : previous[m, task, arm, version], task, arm] = True
        old.append({"checks": prior})
    stable = d["old"] == d["now"]
    z = {
        "checks": checks,
        "direct": np.ones((32, 2, 3), dtype=bool),
        "summary": checks.mean(1),
        "stable": checks[:, stable].mean(1),
        "changed": checks[:, ~stable].mean(1),
        "paths": np.array([12, 12]),
        "path": np.array([True, True]),
        "paired": np.array([[0, 8, 8], [0, 8, 8]]),
        "restored": np.array([0.003, 0.003]),
        "pass": np.array([True, True]),
        "delta": np.array([0, 17, 16])[:, None] - previous,
        "maxPrior": previous.max(-1),
        "improve": np.array([True, False]),
    }
    return d, *old, y, z


class PlaceholderReplay(unittest.TestCase):
    def test_signed_counts_against_each_example(self):
        d, first, second, y, z = example()
        result = verify(d, first, second, y, z)
        np.testing.assert_array_equal(result["improve"], [True, False])
        np.testing.assert_array_equal(result["delta"][0, :, 2], [[4, 5], [5, 4]])
        np.testing.assert_array_equal(result["delta"][0, 1, 0], [-2, -3])
        with self.assertRaises(AssertionError):
            verify(d, second, first, y, z)

    def test_original_gates_are_required(self):
        d, first, second, y, z = example()
        y["contrast"][0, 11, 1, 2] = 0.001
        y["restore"][1, 31, 0] = 0.00301
        z["paths"][0] = 11
        z["path"][0] = False
        z["restored"][1] = 0.00301
        z["pass"][:] = False
        with self.assertRaises(AssertionError):
            verify(d, first, second, y, z)
        z["improve"][:] = False
        verify(d, first, second, y, z)

    def test_paired_successes_require_both_rows(self):
        d, first, second, y, z = example()
        # Keep the same number of exact cases and the same stable/changed totals.
        y["suffix"][0, 15, 1, 2] = "invalid"
        y["suffix"][0, 16, 1, 2] = y["suffix"][0, 16, 1, 1]
        z["checks"][0, 15, 1, 2] = False
        z["checks"][0, 16, 1, 2] = True
        with self.assertRaises(AssertionError):
            verify(d, first, second, y, z)
        z["paired"][0, 2] = 7
        z["pass"][0] = z["improve"][0] = False
        verify(d, first, second, y, z)

    def test_bad_layout_and_captures(self):
        d, first, second, y, z = example()
        with self.assertRaises(ValueError):
            verify(d, first, second, y, {**z, "delta": z["delta"].astype(float)})
        with self.assertRaises(ValueError):
            verify(d, {"checks": first["checks"][:, :-1]}, second, y, z)
        for name in ("restore", "contrast"):
            bad = y[name].copy()
            bad.flat[0] = np.nan
            with self.assertRaises(ValueError):
                verify(d, first, second, {**y, name: bad}, z)
        z["maxPrior"][1, 1, 2] += 1
        with self.assertRaises(AssertionError):
            verify(d, first, second, y, z)


if __name__ == "__main__":
    unittest.main()
