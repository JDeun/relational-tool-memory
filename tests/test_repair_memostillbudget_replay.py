"""Synthetic budget trees with exact direct rules and imperfect hidden writes."""

import unittest

import numpy as np
import rtm_repair_memostillbudget_policy as p
from rtm_repair_memopair_support import table
from rtm_repair_memostillbudget_score import evaluate
from rtm_repair_memostillbudget_verify import verify


def fixture():
    rng = np.random.default_rng(5936)
    rules = table()
    rows = np.arange(256)
    states = np.array([rng.permutation(8) for _ in rows])
    # States zero and two distinguish the four rules for quantity and main.
    choice = np.zeros(256, int)
    follow = np.full((256, 2), 2, int)
    support = np.tile(np.arange(8) < 4, (256, 1))
    eligible = support[:, None] & (rules[:, 0] == np.arange(2)[:, None])
    resolved = np.empty((256, 2, 2), int)
    scores = rng.integers(-2, 3, size=(2, 256, 3, 8)).astype(float)
    slot = np.empty((2, 256, 2, 3), int)
    actions = np.zeros((2, 256, 2, 8, 10), bool)
    for bit in (0, 1):
        ids = np.flatnonzero(eligible[0, bit])
        for reply in (0, 1):
            resolved[:, bit, reply] = ids[rules[ids, 2] == reply][0]
        for j in range(2):
            for reader in range(3):
                ranked = ids[
                    np.argsort(-scores[j, :, reader][:, ids], axis=1, kind="stable")
                ]
                if not reader:
                    slot[j, :, bit, :2] = ranked
                    slot[j, :, bit, 2] = np.flatnonzero(
                        (rules[:, 0] == bit) & ~support[0]
                    )[0]
                actions[j, :, bit, :, 6 + reader] = rules[ranked[:, :1], states]
    writes = rules[slot[..., None], states[None, :, None, None, :]].astype(bool)
    # Model zero misses only the follow-up row. Model one misses only
    # the originally queried row. Only the former must lose scored credit.
    writes[0] ^= states[:, None, None] == 2
    writes[1] ^= states[:, None, None] == 0
    actions[..., 0] = writes[:, :, :, 0]
    gate = {
        "states": states,
        "choice": choice,
        "follow": follow,
        "support": support,
        "one": eligible,
        "resolved": resolved,
        "scores": scores,
        "slot": slot,
        "actions": actions,
        "writes": writes,
    }
    first, second = rows % 2, rows // 2 % 2
    truth = rules[resolved[rows, first, second, None], states]
    z = {
        "reply": first,
        "second": second,
        "keep": states != 0,
        "target": truth,
        "group": rng.permutation(256) % 32,
    }
    a = p.stack([p.freeze(gate, j) for j in range(2)])
    result = p.stack([evaluate(a, z, j) for j in range(2)])
    return gate, z, a, result


class TestStillBudgetReplay(unittest.TestCase):
    def test_all_paths_keep_follow_up_row(self):
        gate, z, a, result = fixture()
        self.assertEqual(a["gap"].shape, (2, 256, 2, 3))
        self.assertEqual(a["one"].shape, (2, 256, 2, 8, 4))
        self.assertEqual(a["two"].shape, (2, 256, 2, 2, 8, 4))
        self.assertFalse(result["two"][0, :, 0].any())
        self.assertTrue(result["two"][1].all())
        self.assertTrue(result["two"][:, :, 1:].all())
        for j in (0, 1):
            rebuilt = verify(gate, z, a, result, j)
            np.testing.assert_array_equal(rebuilt["selected"].sum(0), 64)
            np.testing.assert_array_equal(result["counts"][j], rebuilt["counts"])

    def test_allocation_independent_of_second_answer(self):
        _, z, a, result = fixture()
        alternative = evaluate(a, dict(z, second=1 - z["second"]), 1)
        np.testing.assert_array_equal(result["one"][1], alternative["one"])
        np.testing.assert_array_equal(result["selected"][1], alternative["selected"])
        self.assertFalse(alternative["two"].any())

    def test_detect_alternate_branch_tampering(self):
        gate, z, a, result = fixture()
        for key in ("one", "two", "gap"):
            bad = a[key].copy()
            values = bad[0, 0, 1 - z["reply"][0]]
            if key == "gap":
                values[0] += 0.25
            else:
                values.flat[0] ^= True
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(gate, z, dict(a, **{key: bad}), result, 0)
        bad = gate["slot"].copy()
        bad[0, 0, 0, :2] = bad[0, 0, 0, 1::-1].copy()
        with self.assertRaises(AssertionError):
            verify(dict(gate, slot=bad), z, a, result, 0)

    def test_detect_scores_and_selections(self):
        gate, z, a, result = fixture()
        for key in (
            "selected",
            "two",
            "one",
            "counts",
            "delta",
            "interval",
            "combined",
        ):
            bad = result[key].copy()
            if bad.dtype.kind == "b":
                bad.flat[0] ^= True
            else:
                bad.flat[0] += 0.25
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(gate, z, a, dict(result, **{key: bad}), 0)
