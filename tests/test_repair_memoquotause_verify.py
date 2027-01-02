"""Counterfactual groups, paired changes and failures on synthetic predictions."""

import unittest

import numpy as np
from rtm_repair_memoquotause_verify import verify


def fixture():
    i = np.arange(128)
    d = {
        "site": np.where(i < 64, "north", "south"),
        "transport": np.where(i % 64 < 32, "openapi", "mcp"),
        "preferred": np.where(i % 32 < 16, "amber", "slate"),
        "old": i // 4 % 2,
        "past": i % 8 >= 4,
        "reliability": i // 8 % 2,
        "mode": i % 4,
        "current": i % 4 != 0,
        "probe": i % 4 != 1,
    }
    ideal = np.empty((64, 2), dtype=int)
    for row in range(64):
        lane = int(row % 32 >= 16)
        quantity = (6, 7, 7, 6)[row % 16 // 4]
        ideal[row] = ((lane, 8), (1 - lane, 8), (lane, quantity), (lane, quantity))[
            row % 4
        ]
    pred = np.repeat(ideal[:, None], 10, axis=1)
    pred[:, 7] = ideal[np.arange(64) ^ 4]
    y = {"pred": np.stack([pred, pred]), "direct": np.repeat(ideal[:, None], 5, axis=1)}
    groups = np.ones((2, 11, 4, 3), dtype=bool)
    groups[:, 7, :, 1:] = False
    changes = np.zeros((2, 11, 3, 2), dtype=int)
    changes[:, :, 2] = 8
    z = {
        "groups": groups,
        "counts": groups.sum(2),
        "changes": changes,
        "aliases": np.zeros((2, 11), int),
        "flips": np.zeros(2, int),
        "pass": np.ones(2, bool),
    }
    return d, y, z


class TestHistoryReplay(unittest.TestCase):
    def test_all_groups_and_row_permutation(self):
        d, y, z = fixture()
        result = verify(d, y, z)
        for key in z:
            np.testing.assert_array_equal(result[key], z[key])
        order = np.random.default_rng(4).permutation(64)
        shuffled = {k: v[np.r_[np.arange(64), order + 64]] for k, v in d.items()}
        verify(shuffled, {"pred": y["pred"][:, order], "direct": y["direct"][order]}, z)

    def test_three_group_boundary_and_one_change_per_edge(self):
        d, y, z = fixture()
        for model, n in enumerate((1, 2)):
            for g in range(n):
                row = g * 16
                # Both fields change on one corner, along both axes.
                y["pred"][model, row, 0] = (1 - g, 2)
                y["pred"][model, row + 4, 7] = (1 - g, 2)
                for arm in (0, 7):
                    z["groups"][model, arm, g, [0, 2]] = False
                    z["changes"][model, arm, 0] += 1
        z["counts"] = z["groups"].sum(2)
        z["pass"][1] = False
        verify(d, y, z)

    def test_alias_and_flip_fail_even_with_four_slot_groups(self):
        d, y, z = fixture()
        y["direct"][3, 0] = (0, 7)
        z["groups"][:, 10, 0, 1:] = False
        z["aliases"][:, 10] = 1
        z["pass"][:] = False
        z["counts"] = z["groups"].sum(2)
        verify(d, y, z)

        d, y, z = fixture()
        y["pred"][1, 0, 7] = (1, 8)
        z["groups"][1, 7, 0, 0] = False
        z["changes"][1, 7, 0] = 1
        z["flips"][1] = 1
        z["pass"][1] = False
        z["counts"] = z["groups"].sum(2)
        verify(d, y, z)

    def test_edges_have_distinct_roles_and_invalid_artifacts_fail(self):
        d, y, z = fixture()
        y["pred"][0, [1, 5], 2] = [1, 3]
        z["changes"][0, 2, 1, 1] = 2
        z["groups"][0, 2, 0, [0, 2]] = False
        z["counts"] = z["groups"].sum(2)
        verify(d, y, z)
        with self.assertRaises(AssertionError):
            verify(d, y, {**z, "changes": z["changes"][..., ::-1]})
        with self.assertRaises(ValueError):
            verify(d, y, {**z, "groups": z["groups"].astype(int)})
        with self.assertRaises(ValueError):
            verify({**d, "mode": np.zeros(128, int)}, y, z)
        y["pred"][0, 0, 1, 1] = 0
        with self.assertRaises(ValueError):
            verify(d, y, z)


if __name__ == "__main__":
    unittest.main()
