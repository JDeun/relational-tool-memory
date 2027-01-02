"""Synthetic crossing, address, interval and capture audit checks."""

import unittest

import numpy as np
from rtm_repair_memotwoacct_data import panel
from rtm_repair_memotwoacct_score import evaluate
from rtm_repair_memotwoacct_verify import _capture, _requests, verify


def fixture():
    def templates(prefix):
        suffix = ["{account}", "{account}", "", "", "{sku}", "{sku}", "{sku}", "{sku}"]
        return [
            [
                [
                    f"{prefix}-{g}-{lang}-{i} {word}".strip()
                    for i, word in enumerate(suffix)
                ]
                for lang in range(2)
            ]
            for g in range(24)
        ]

    train, test = templates("old"), templates("fresh")
    x = panel(train, 839801)
    y = panel(test, 839802)
    public = {
        "train": x["test"],
        "test": y["test"],
        "sign": 2 * np.column_stack((x["account"] == x["first"], x["kind"] == 0)) - 1,
        "ordinary": np.array([["", "", "", "ordinary"]] * 120),
    }
    return train, test, public, y


def decisions(y):
    scores = np.random.default_rng(515).normal(size=(2, 888, 7, 2))
    scores[..., 6, :] = 1
    for arm in (3, 5):
        scores[1, :, arm] = scores[0, :, arm]
    # First arm is a perfect classifier apart from unaddressed ordinary prompts.
    scores[:, :768, 0, 0] = np.where(y["first"] == y["account"], 1, -1)
    scores[:, :768, 0, 1] = np.where(y["kind"] == 0, 1, -1)
    scores[:, 768:, 0, 1] = -1
    scores[1, 768, 0, 1] = 1
    first, permit = scores[..., 0] >= 0, scores[..., 1] > 0
    route = np.full((2, 888, 7), -1, dtype=np.int8)
    route[:, :768] = np.where(
        permit[:, :768], y["first"][None, :, None] ^ ~first[:, :768], -1
    )
    return {"scores": scores, "route": route, "first": first, "permit": permit}


class TwoAccountVerify(unittest.TestCase):
    def test_matching_metrics_and_ordinary_guard(self):
        train, test, panel_data, y = fixture()
        labels, overlap = _requests(panel_data, train, test)
        np.testing.assert_array_equal(overlap, 0)
        p = decisions(y)
        z = evaluate(y, p)
        out = verify(panel_data["test"], labels, p, z)
        np.testing.assert_array_equal(out["strict"], [True, False])
        np.testing.assert_array_equal(out["addressless"], 120)
        np.testing.assert_array_equal(labels["balance"], 24)
        for obj, key, row in (
            (p, "route", (0, 8, 0)),
            (p, "route", (0, 768, 0)),
            (z, "interval", (0, 0, 0)),
        ):
            obj[key][row] += 1
            with self.assertRaises(AssertionError):
                verify(panel_data["test"], labels, p, z)
            obj[key][row] -= 1

    def test_sign_and_split_integrity(self):
        train, test, panel_data, _ = fixture()
        panel_data["sign"][0, 1] *= -1
        with self.assertRaises(AssertionError):
            _requests(panel_data, train, test)
        panel_data["sign"][0, 1] *= -1
        panel_data["test"] = panel(train, 839802)["test"]
        with self.assertRaises(AssertionError):
            _requests(panel_data, train, train)

    def test_capture_index_and_padding(self):
        parts = np.array(
            [["a", "b", "c", "d"], ["b", "a", "c", "e"], ["", "", "", "f"]]
        )
        x = {
            "means": np.zeros((3, 4, 2)),
            "last": np.ones((3, 2)),
            "depth": np.asarray(4),
            "top": np.ones(3, dtype=int),
            "single": np.zeros((4, 2)),
            "index": np.array([[1, 2, 3], [2, 1, 3], [0, 0, 0]]),
            "bounds": np.array(
                [[[0, 1], [1, 2], [2, 3], [3, 4]]] * 2 + [[[0, 0]] * 3 + [[0, 1]]]
            ),
            "tokens": np.array([[1, 2, 3, 4], [2, 1, 3, 5], [6, -1, -1, -1]]),
            "singleTokens": np.array([[1], [2], [3]]),
        }
        np.testing.assert_array_equal(_capture(parts, x), [2, 4, 3, 4])
        for key, row in (
            ("index", (0, 0)),
            ("tokens", (2, 1)),
            ("singleTokens", (0, 0)),
        ):
            x[key][row] += 1
            with self.assertRaises(AssertionError):
                _capture(parts, x)
            x[key][row] -= 1
