"""Hand-calculated cases for the standalone archive checker."""

import unittest

from rtm_revive_recount import ROWS, TICKS, N, recount, verify


def sample(target=0):
    prior = [17, target, 1, target]
    history = [(prior + [target] * TICKS)[i : i + 4] for i in range(TICKS)]
    return {
        "rows": ROWS,
        "ticks": TICKS,
        "controls": ["direct"],
        "pred": {"inside": [target] * N, "direct": [17] * N, "blind": [target] * N},
        "actions": {"inside": [2] * N, "direct": [0] * N, "blind": [-1] * N},
        "answers": [target] * N,
        "past": history * ROWS,
        "kind": ["stay"] + ["partial"] * (N - 1),
        "shift": [i // TICKS % 2 == 1 and i % TICKS < 4 for i in range(N)],
    }


class RecountTests(unittest.TestCase):
    def test_delays_and_old_pair(self):
        raw = sample()
        raw["pred"]["inside"][:3] = [17, 1, 1]
        c = recount(raw)["methods"]["inside"]
        self.assertEqual(c["overall"]["wrong_restore"], 3)
        self.assertEqual(c["overall"]["first"], N - 1)
        self.assertEqual(c["overall"]["second"], N - 3)
        self.assertEqual(
            c["overall"]["delays"],
            {"0": ROWS * (TICKS - 2) - 3, "1": 1, "2": 1, "3": 1},
        )
        self.assertEqual(c["kind"]["stay"]["delays"]["3"], 1)
        self.assertEqual(c["shift"]["true"]["n"], ROWS * 2)

    def test_excluding_full_stream(self):
        raw = sample()
        raw["pred"]["direct"][TICKS:] = [0] * (N - TICKS)
        out = recount(raw)
        both = out["comparisons"]["direct"]["both"]
        self.assertEqual(both, {"gain": 16, "loss": 0, "gap": 16, "leave_min": 0})
        self.assertFalse(out["pass"])

    def test_summary_and_tampering(self):
        trials = [sample(), sample(34)]
        summaries = [recount(x) for x in trials]
        check = verify(trials, summaries)
        self.assertEqual(check["gates"], [True, True])
        self.assertEqual(check["checked_counts"], 2 * (3 * (7 * 9 + 5) + 2 * 14))
        summaries[1]["methods"]["blind"]["actions"]["-1"] -= 1
        with self.assertRaises(ValueError):
            verify(trials, summaries)

    def test_reject_broken_timeline(self):
        raw = sample()
        raw["past"][1][-1] = 7
        with self.assertRaises(ValueError):
            recount(raw)
