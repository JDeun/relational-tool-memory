import unittest

import numpy as np
from rtm_switch_tool import build
from rtm_switch_trial import Journal, evaluate, replay, scenarios, texts, train


class TrialTest(unittest.TestCase):
    def test_journal(self):
        x = np.eye(3)
        b = Journal(x)
        u = x[0].copy()
        b.put(0, x[1], u)
        u[0] = 5
        np.testing.assert_equal(b.read(0), np.zeros(3))
        np.testing.assert_equal(b.read(1), x[1])
        b.withdraw(0)
        np.testing.assert_equal(b.read(0), x[0])
        a, b, c = replay(x, [0], x[[1]], x[[0]])
        np.testing.assert_equal(a, c)
        np.testing.assert_equal(b, x[[0]])

    def test_observations(self):
        g = {"inputs": ["1", "2", "secret"], "observed": [["a", "b"]]}
        self.assertEqual(texts([g]), ["1=a;2=b;"])

    def test_all_donors(self):
        rows = list(scenarios(4))
        self.assertEqual(len(set(rows)), 96)
        for k, g, s, a, j, d, t in rows:
            bit = 2 >> a
            self.assertEqual(j == g, k == "same")
            self.assertEqual(t, (s & ~bit) | (d & bit))
            self.assertEqual(s == t, k == "placebo")
            self.assertNotEqual(d, t)

    def test_structured_representation(self):
        protocol = build()

        def fake(n):
            return np.array(
                [[s // 2, s % 2, (-1.0) ** g] for g in range(n) for s in range(4)],
                float,
            )

        x = fake(6)

        # A nonlinear readout can decode the interaction of two binary axes.
        def ff(h, external=False):
            return np.column_stack((h, h[:, 0] * h[:, 1]))

        fit, _ = train(x, ff(x), protocol["train"])
        h = fake(4)
        results = evaluate(
            protocol["A"],
            h,
            ff(h),
            fit,
            ff,
            np.eye(3)[[2, 2]],
            np.random.default_rng(512109903),
        )
        for row in results["rows"]:
            self.assertEqual(row["pred"]["swap"], row["pred"]["direct"])
            self.assertEqual(row["pred"]["natural"], row["pred"]["direct"])
        self.assertTrue(all(results["checks"]["diagonal"]))
