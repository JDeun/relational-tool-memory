"""R1870/71. Test projection axes, equality, and controls using synthetic outcomes."""

import unittest

import numpy as np
import rtm_carry_probe_projection_score as score

study = score.study


class ProjectionTests(unittest.TestCase):
    def test_boundary_and_ties(self):
        p = np.array([0.25, 0.75, 0.25, 0.75, 0.25, 0.25, 0.25])
        q = np.array([0.75, 0.25, 0.75, 0.25, 0.25, 0.75, 0.75])
        h = np.array([1.0, 0.0, 0.0, 1.0, 0.9, 0.5, 1.0])
        out = study.options(
            p, q, dict.fromkeys(study.transfer.modes, h), np.arange(7) < 6
        )
        np.testing.assert_array_equal(
            out["cause"], [0.75, 0.25, 0.25, 0.75, 0.25, 0.5, 0.25]
        )
        np.testing.assert_array_equal(
            out["nearest"], [0.75, 0.25, 0.25, 0.75, 0.25, 0.25, 0.25]
        )
        np.testing.assert_array_equal(
            out["reverse"], [0.25, 0.75, 0.5, 0.5, 0.25, 0.25, 0.25]
        )
        self.assertEqual(out["raw"][-1], p[-1])

    def test_readout_isolation_and_scoring(self):
        rng = np.random.default_rng(187001)
        shape = (3, 4, 6)
        lag = np.broadcast_to(np.arange(6) - 1, shape)
        baseline = rng.random((6, *shape))
        baseline[:, lag <= 0] = baseline[0, lag <= 0]
        signals = {
            r + "_" + k: rng.random(shape)
            for r in study.READERS
            for k in study.transfer.modes
        }
        before = study.build(baseline, lag, signals)
        m = study.READERS[0]
        signals[m + "_cause"] = baseline[0]
        after = study.build(baseline, lag, signals)
        for k, v in after.items():
            if not k.startswith(m + "_"):
                np.testing.assert_array_equal(before[k], v)
        groups = dict.fromkeys(
            ["later", "change", "fault", "ruleReturn", "faultReturn", "novel"], lag > 0
        )
        row = score.assess(
            m, after, rng.integers(0, 2, shape), groups, np.ones((2, 12))
        )
        self.assertEqual(row["keep"], 48)
        self.assertEqual(row["margins"]["keep"], [0.0, 0.0, 0.0])
        self.assertFalse(row["pass"])
