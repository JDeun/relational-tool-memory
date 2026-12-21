"""Checks on the separation of historical evidence, causes and new calls."""

import unittest

import numpy as np
import rtm_repair_cause_score as score
from test_repair_cause_reference import reference

plan = score.plan


class TestCause(unittest.TestCase):
    def test_split(self):
        packet, hidden = plan.world(plan.TEST)
        self.assertEqual(
            set(packet), {"past", "recorded", "target", "episode", "count"}
        )
        self.assertEqual(len(packet["past"]), 1536)
        self.assertFalse((packet["past"] == packet["target"][:, None]).all(-1).any())
        self.assertTrue((packet["target"].sum(-1) == 2).all())
        self.assertTrue(
            (
                hidden["result"][hidden["group"] == 3]
                == hidden["base"][hidden["group"] == 3, None]
            ).all()
        )

    def test_exhaustive_bayes(self):
        p, h = plan.world(707, True, 25)
        y = plan.evidence(p)[0]
        prob = plan.exact(p)
        utility = plan.variance(prob, y)
        which = plan.select(prob, y)
        reply = h["result"][np.arange(len(which)), which]
        post = plan.posterior(prob, y, which, reply)
        for i in range(len(which)):
            args = [p[k][i] for k in ("past", "recorded", "target", "episode", "count")]
            prob1, gain = reference(*args, int(which[i]), int(reply[i]))
            self.assertAlmostEqual(float(prob1), post[i])
            np.testing.assert_allclose(np.array(gain, float), utility[i], atol=1e-12)

    def test_ignoring_source(self):
        p, _ = plan.world(708, True, 128)
        other = {**p, "episode": 1 - p["episode"], "count": 4 - p["count"]}
        np.testing.assert_array_equal(plan.exact(p, False), plan.exact(other, False))
        np.testing.assert_allclose(plan.exact(p), plan.exact(other), atol=1e-12)
        np.testing.assert_array_equal(
            plan.inputs(p, False).numpy(), plan.inputs(other, False).numpy()
        )

    def test_zero_width(self):
        for dev in (True, False):
            n = 528 if dev else 288
            a = {"family": np.arange(48) % 6, "dev_family": np.arange(96) % 12}
            v = {
                k: np.zeros((n, 0 if k == "gate" else 2), np.float32)
                for k in score.policy.run.old.FIELDS
            }
            x, y = score.policy.run.build(a, v, dev)
            self.assertEqual(x["gate"].shape, (96 if dev else 48, 2, 0))
            self.assertTrue(np.isfinite(y.numpy()).all())

    def test_disjoint_inputs(self):
        for f, j in np.ndindex(6, 2):
            seen = set()
            for stage in ("past", "experiment", "probe", "target"):
                x, y = [score.data.tools.call(f, j, k, stage) for k in (0, 1)]
                self.assertEqual(x[0], y[0])
                self.assertNotEqual(x[1], y[1])
                seen.add(x[0])
            self.assertEqual(len(seen), 4)
