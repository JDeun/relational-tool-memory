"""Synthetic checks of SQL budgets, partial visibility and shared rank draws."""

import sqlite3
import unittest
from contextlib import closing
from math import tanh
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayimpact_extra as extra


def run(scores, worlds=3):
    return extra.generate(scores, worlds, seed=108, ties=411)


def ranked(plain, uncertain, tie, k, start):
    """Rank a single block independently using scalar tuple comparisons."""

    def key(i):
        if k == 2:
            return (tie[i],)
        n = (0, 1, 0, 4)[k]
        gap = sum(abs(tanh(a) - tanh(b)) for a, b in plain[i, :n])
        return (not uncertain[i], -gap, tie[i])

    return sorted(range(start, start + 8), key=key)[:3]


class ImpactExtraTest(unittest.TestCase):
    def test_fresh_sql_per_world_and_per_arm_and_no_labels(self):
        scores = np.random.default_rng(14).normal(size=(2, 64, 4, 2))
        logs = []
        install = extra.service._install

        def traced(db, seed):
            install(db, seed)
            logs.append([])
            db.set_trace_callback(logs[-1].append)

        with (
            patch.object(extra.service, "_install", side_effect=traced),
            patch.object(
                extra.service, "labels", side_effect=AssertionError("outcome leak")
            ),
            patch.object(
                extra.data, "labels", side_effect=AssertionError("outcome leak")
            ),
        ):
            out = run(scores)
        self.assertEqual(len(logs), 3)
        self.assertEqual(
            set(out),
            {
                "seeds",
                "histories",
                "changed",
                "tie",
                "errorRank",
                "calls",
                "observed",
                "choice",
                "group",
            },
        )
        for value in out.values():
            self.assertEqual(value.dtype, np.int64)
        seeds = np.random.default_rng(108).integers(1, 2**31, size=3)
        np.testing.assert_array_equal(out["seeds"], seeds)
        ranks = np.random.default_rng(411)
        for w, log in enumerate(logs):
            np.testing.assert_array_equal(out["tie"][w], ranks.permutation(64))
            np.testing.assert_array_equal(out["errorRank"][w], ranks.permutation(64))
            self.assertEqual(log[:2], [extra.service._HISTORY, extra.service._CHANGED])
            self.assertEqual(len(log), 2 + 2 * 4 * 24)
            old = out["histories"][w]
            history = old[:, :, 2] == old[:, :, 1]
            uncertain = (history[:, 0] != history[:, 1]) | (out["changed"][w] == 1)
            with closing(sqlite3.connect(":memory:")) as db:
                install(db, seeds[w])
                for m, k in np.ndindex(2, 4):
                    index = (m, w, k)
                    ids = []
                    for start in range(0, 64, 8):
                        ids.extend(
                            ranked(scores[m], uncertain, out["tie"][w], k, start)
                        )
                    used = np.flatnonzero(out["calls"][index])
                    np.testing.assert_array_equal(used, sorted(ids))
                    begin = 2 + (4 * m + k) * 24
                    self.assertEqual(
                        log[begin : begin + 24],
                        [extra.service._PROBE.replace("?", str(i)) for i in used],
                    )
                    errors = sorted(ids, key=out["errorRank"][w].__getitem__)[:6]
                    for i in range(64):
                        if i in ids:
                            a, b, answer = db.execute(
                                extra.service._PROBE, (i,)
                            ).fetchone()
                            if i in errors:
                                answer = b if answer == a else a
                            reply, choice, group = (a, b, answer), int(answer == b), 0
                        else:
                            reply = (-1, -1, -1)
                            choice, group = int(history[i, 0]), 1 if uncertain[i] else 2
                        self.assertEqual(tuple(out["observed"][index][i]), reply)
                        self.assertEqual(out["choice"][index][i], choice)
                        self.assertEqual(out["group"][index][i], group)

    def test_ties_and_future_requests_do_not_change_online_strategy(self):
        plain = np.zeros((2, 64, 4, 2))
        base = run(plain)
        for k in (1, 3):
            np.testing.assert_array_equal(
                base["calls"][:, :, k], base["calls"][:, :, 0]
            )
        plain[:, :, 1:, 0] = np.linspace(-2, 2, 64)[:, None]
        later = run(plain)
        for key in ("observed", "choice", "group", "calls"):
            np.testing.assert_array_equal(base[key][:, :, :3], later[key][:, :, :3])
        self.assertTrue((base["calls"][:, :, 3] != later["calls"][:, :, 3]).any())

    def test_report_order_and_joint_sign_reversal_are_invisible(self):
        plain = np.random.default_rng(102).normal(size=(2, 64, 4, 2))
        base = run(plain, 1)
        reversed_pair = run(-plain[..., ::-1], 1)
        for key in base:
            np.testing.assert_array_equal(base[key], reversed_pair[key])

    def test_only_finite_complete_scores(self):
        plain = np.zeros((2, 64, 4, 2))
        for invalid in (plain[0], plain.astype(int), plain[:, :, :1]):
            with self.assertRaises(ValueError):
                run(invalid)
        with self.assertRaises(ValueError):
            run(plain, 0)
        plain[0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            run(plain)
