"""R3116. Reconstruct sparse objectives and verify exact numerical certificates."""

import json
import unittest

import numpy as np
import rtm_carry_online_current_increment_bounds_checks as verify
import rtm_carry_online_current_increment_strength as study


def dense(row, size):
    matrix = np.zeros((2, 24, size))
    target = []
    for i, r in enumerate(row["constraints"]):
        target.append(r["target"])
        used = set()
        for j, a, q in r["entries"]:
            assert 0 <= j < size and j not in used
            matrix[:, i, j] = (a, q)
            used.add(j)
    active = matrix[1].sum(axis=0) > 0
    assert active.sum() == row["activeCells"] and not matrix[:, :, ~active].any()
    return {
        **row,
        "linear": matrix[0][:, active].tolist(),
        "penalty": matrix[1][:, active].tolist(),
        "target": target,
        "fractions": np.array(row["fractions"])[active].tolist(),
    }


class Strength(unittest.TestCase):
    def test_bounds(self):
        d = json.loads(
            study.SOURCE.with_name("rtm-autoresearch-3116-strength.json").read_text()
        )
        for k, size in study.LEVELS.items():
            for row in d["results"][k].values():
                self.assertEqual(verify.check(dense(row, size)), row["status"])
                self.assertLess(row["replayError"], 1e-12)
        for field in ("pathCounts", "weightedRequests"):
            full = np.array(d[field]["both"]).reshape(4, 4, 36)
            for i, k in enumerate(("strength", "movement")):
                np.testing.assert_array_equal(full.sum(i).ravel(), d[field][k])

    def test_bucket(self):
        np.testing.assert_array_equal(
            study.bucket([0.0, -1 / 256, 1 / 64, -1 / 16, 0.5]), [0, 1, 2, 3, 3]
        )

    def test_prearrival(self):
        steps = np.array([[10, 20, 21, 22, 23, 24, 25, 26]])
        stop = np.zeros((1, 9), int)
        base = np.zeros((1, 9, 64))
        full = np.ones((1, 9, 8, 64))
        cells = study.groups(steps, stop, stop, stop, base, full)
        self.assertFalse(cells["both"][..., :12].any())
        self.assertTrue((cells["both"][..., 12] == 108).all())
        base[:, :, 15:] = 0.5
        other = study.groups(steps, stop, stop, stop, base, full)
        np.testing.assert_array_equal(other["both"][..., :15], cells["both"][..., :15])
        self.assertEqual(other["both"][0, 0, 15], 558)


if __name__ == "__main__":
    unittest.main()
