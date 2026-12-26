"""Synthetic binary question trees for the R8345 and R8346 replays."""

import unittest

import numpy as np
import rtm_repair_memotwinextra_policy as p
from rtm_repair_memotwinextra_score import evaluate
from rtm_repair_memotwinextra_verify import verify


def fixture():
    rng = np.random.default_rng(5409)
    states = np.stack([rng.permutation(8) for _ in range(128)])
    # Four candidates. State 0 distinguishes two pairs and state 2
    # separates their members. Both replies vary across requests.
    rules = p.h.table()
    first = np.arange(128) % 2
    second = np.arange(128) // 2 % 2
    eligible = np.zeros((128, 2, 8), bool)
    resolved = np.empty((128, 2, 2), dtype=int)
    for bit in (0, 1):
        eligible[:, bit, :4] = rules[:4, 0] == bit
        for answer in (0, 1):
            resolved[:, bit, answer] = np.flatnonzero(
                eligible[0, bit] & (rules[:, 2] == answer)
            )[0]
    exact = rules[resolved[..., None], states[:, None, None, :]].astype(bool)
    gate = {
        "states": states,
        "treechoice": np.zeros(128, int),
        "treeone": eligible,
        "treefollow": np.full((128, 2), 2, int),
        "treeresolved": resolved,
        "two": np.stack([exact ^ (states[:, None, None] == 2), exact]),
    }
    text = {
        "scores": rng.integers(-5, 5, size=(2, 128, 8, 7, 8)).astype(float),
        "actions": rng.random((2, 128, 2, 8, 13)) < 0.5,
    }
    z = {
        "reply": first,
        "second": second,
        "target": exact[np.arange(128), first, second],
        "keep": states != 0,
        "remain": (states != 0) & (states != 2),
        "group": rng.permutation(128) % 16,
    }
    a = p.h.stack([p.freeze(gate, text, j) for j in range(2)])
    result = p.h.stack([evaluate(a, z, j) for j in range(2)])
    return gate, text, a, z, result


class TestExtraReplay(unittest.TestCase):
    def test_actual_and_fixed_rows(self):
        args = fixture()
        result = args[-1]
        for j in range(2):
            verified = verify(*args, j)
            np.testing.assert_array_equal(verified["selected"].sum(0), 32)
            np.testing.assert_array_equal(verified["counts"], result["counts"][j])
        self.assertTrue(result["two"].all())
        np.testing.assert_array_equal(
            result["counts"][0, :3] - result["fixedCounts"][0, :3], 32
        )
        np.testing.assert_array_equal(
            result["counts"][:, 3:], result["fixedCounts"][:, 3:]
        )
        np.testing.assert_array_equal(result["counts"][1], result["fixedCounts"][1])

    def test_budget_ignores_second_reply(self):
        _, _, a, z, result = fixture()
        alternate = evaluate(a, dict(z, second=1 - z["second"]), 0)
        np.testing.assert_array_equal(alternate["selected"], result["selected"][0])
        np.testing.assert_array_equal(alternate["one"], result["one"][0])
        self.assertFalse(alternate["two"].any())

    def test_reject_tampering_in_unused_branch_and_metrics(self):
        gate, text, a, z, result = fixture()
        margin = a["margin"].copy()
        margin[0, 0, 1 - z["reply"][0], 0] += 1
        with self.assertRaises(AssertionError):
            verify(gate, text, dict(a, margin=margin), z, result, 0)
        for key in ("selected", "counts", "fixedCounts", "fixedInterval"):
            value = result[key].copy()
            if value.dtype.kind == "b":
                value.flat[0] ^= True
            else:
                value.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(gate, text, a, z, dict(result, **{key: value}), 0)
