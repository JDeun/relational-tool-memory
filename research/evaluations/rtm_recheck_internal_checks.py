"""Check R922 sequential decisions, prefix isolation and archived read validation."""

import unittest

import numpy as np
import rtm_recheck_internal as evaluate

train, p = evaluate.train, evaluate.learn.policy


class InternalTests(unittest.TestCase):
    def test_all_pairs_follow_visible_nodes_only(self):
        self.assertEqual(train.NODES, [p.NODES[i] for i in evaluate.learn.ACTIVE])
        self.assertEqual(train.PAIRS, list(p.PAIRS))

        def query(ids):
            result = []
            for idx in ids:
                i, node = divmod(idx, 27)
                first, second = p.PAIRS[i]
                old, now = train.NODES[node]
                self.assertLessEqual(now, second)
                self.assertEqual(old, first if first < now else -1)
                result.append(0 if now in (first, second) else -1)
            return result

        margins = np.zeros((28, 27))
        pairs, trace = train.sequential(margins, query)
        self.assertEqual(pairs, list(range(28)))
        np.testing.assert_array_equal(pairs, evaluate.chronological(margins, trace))

    def test_equivalence_and_tamper(self):
        rng = np.random.default_rng(92202)
        margin = rng.normal(size=(384, 27))
        scores = rng.normal(size=(384, 27))
        table = np.full((384, 36), np.nan)
        table[:, evaluate.learn.ACTIVE] = margin + scores
        pairs, trace = train.sequential(margin, lambda ids: scores.ravel()[ids])
        np.testing.assert_array_equal(pairs, p.rank(table))
        self.assertEqual(len(trace), len({v[0] for v in trace}))
        for bad in (trace[::-1], trace + [trace[0]], [[0, float("nan")]] + trace[1:]):
            with self.assertRaises(AssertionError):
                evaluate.chronological(margin, bad)

    def test_forced_actions_never_query(self):
        pairs, trace = train.sequential([[0] * 27], lambda ids: [-1] * len(ids))
        self.assertEqual(pairs, [27])
        self.assertEqual(len(trace), 6)
        self.assertEqual(
            [train.NODES[idx] for idx, _ in trace], [(-1, j) for j in range(6)]
        )
