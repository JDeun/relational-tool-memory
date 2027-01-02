"""Small synthetic cases for independent counting and observation checks."""

import unittest
from copy import deepcopy

import numpy as np
from rtm_qos_audit import _valid, _verify


def fixture():
    n = 8
    data = {
        "targets": np.array(
            [
                [1, 2, 1, 2],
                [1, 2, 2, 1],
                [2, 1, 1, 2],
                [2, 1, 2, 1],
                [np.nan, 1, 2, 3],
                [0, 1, 3, 2],
                [2, 2, 3, 4],
                [2, 3, 4, 4],
            ],
            float,
        ),
        "site": np.array([1, 1, 2, 2, 3, 3, 4, 4]),
        "time": np.array([32, 36, 33, 37, 38, 39, 40, 41]),
        "h": np.zeros((n, 12, 12)),
        "candidates": np.arange(n * 8, dtype=float).reshape(n, 8).copy(),
    }
    data["candidates"][0, 1] = np.nan
    data["h"][0, -1, :] = np.nan
    left = np.zeros((n, 4))
    right = np.tile([1.0, 0.0, 1.0, 0.0], (n, 1))
    raw = {
        "trust": np.ones(n),
        "drift": np.zeros(n),
        "restored_all": np.ones(n, bool),
        "hit": np.ones(n, bool),
        "switch": np.zeros(n, bool),
        "restored": left.copy(),
        "audited": left.copy(),
        "bad": right.copy(),
    }
    for policy, pair in (
        ("past", [0, 1]),
        ("fixed", [0, 1]),
        ("direct", [2, 3]),
        ("learned", [1, 7]),
    ):
        raw[policy + "_pick"] = np.tile(pair, (n, 1))
        raw[policy + "_obs"] = (
            np.full((n, 2), np.nan)
            if policy == "past"
            else data["candidates"][:, pair].copy()
        )
    raw["outside_pick"] = raw["learned_pick"].copy()
    raw["learned_inside"] = left.copy()
    raw["direct_inside"] = right.copy()
    scores = {
        k: {"first": 2, "second": 2, "both": 1}
        for k in ("bad", "restored", "audited", "learned_inside", "direct_inside")
    }

    def row(num, s, t):
        return {
            "gain": num,
            "loss": num,
            "gap": 0,
            "leave_site_min": s,
            "leave_time_min": t,
        }

    comparison = {
        "left": "learned_inside",
        "right": "direct_inside",
        "first": row(2, -2, 0),
        "second": row(2, 0, -2),
        "both": row(1, -1, -1),
    }
    report = {
        "n": n,
        "eligible": 4,
        "repeat": 0,
        "scores": scores,
        "comparisons": {"a": comparison},
    }
    return data, raw, report


class AuditTest(unittest.TestCase):
    def test_ties(self):
        d, r, s = fixture()
        self.assertEqual(_valid(d["targets"]), set(range(4)))
        _verify(d, r, s)

    def test_ledger(self):
        d, r, s = fixture()
        for key, value in [
            ("past_obs", 1),
            ("fixed_obs", 7),
            ("direct_obs", 9),
            ("learned_obs", 0),
            ("direct_pick", 3),
            ("outside_pick", -1),
            ("learned_pick", 9),
            ("restored", 2),
            ("audited", 2),
            ("bad", np.inf),
        ]:
            with self.subTest(key=key):
                bad = deepcopy(r)
                bad[key][0, 0] = value
                with self.assertRaises(ValueError):
                    _verify(d, bad, s)
        for key in ("restored_all", "hit"):
            bad = deepcopy(r)
            bad[key][0] = False
            with self.assertRaises(ValueError):
                _verify(d, bad, s)

    def test_differences(self):
        d, r, s = fixture()
        for metric in ("first", "second", "both"):
            for k in ("gain", "gap", "loss", "leave_site_min", "leave_time_min"):
                bad = deepcopy(s)
                bad["comparisons"]["a"][metric][k] += 1
                with self.assertRaises(ValueError):
                    _verify(d, r, bad)

    def test_eligibility(self):
        d, r, s = fixture()
        for k in ("n", "eligible"):
            bad = deepcopy(s)
            bad[k] += 1
            with self.assertRaises(ValueError):
                _verify(d, r, bad)
        for key in s["scores"]:
            bad = deepcopy(s)
            bad["scores"][key]["both"] = 0
            with self.assertRaises(ValueError):
                _verify(d, r, bad)
