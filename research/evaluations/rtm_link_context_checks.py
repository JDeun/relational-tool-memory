"""Exhaustive tiny controls for conditional linkage and crossed decisions."""

import unittest

import numpy as np
import rtm_link_context as study
import rtm_link_split_score as scoring


class LinkChecks(unittest.TestCase):
    def test_leave_four(self):
        rng = np.random.default_rng(1195)
        x = rng.random((16, 2))
        b = rng.integers(0, 2, 16)
        cat = rng.integers(0, 5, 16)
        twin = np.arange(16) ^ 8
        for width in study.WIDTHS:
            w = study.kernel(x, x, b, b, width)
            result = study.pair_loss(w, cat, twin)
            ref = []
            for i, j in zip(*np.triu_indices(16, 1), strict=True):
                if twin[i] == j:
                    continue
                keep = np.ones(16, bool)
                keep[[i, j, twin[i], twin[j]]] = False
                masses = 1 + w[[i, j]][:, keep] @ np.eye(12)[cat[keep]]
                correct = masses[0, cat[i]] * masses[1, cat[j]]
                alt = masses[0, cat[j]] * masses[1, cat[i]]
                ref.append(np.log((correct + alt) / correct))
            np.testing.assert_allclose(result, ref, rtol=0, atol=1e-13)
            np.testing.assert_array_equal(w, study.kernel(x, x, 1 - b, 1 - b, width))

    def test_no_self_vote(self):
        ids = np.arange(8)
        w = np.eye(8) + np.eye(8)[ids ^ 4]
        loss = study.pair_loss(w, ids, ids ^ 4)
        np.testing.assert_allclose(loss, np.log(2), rtol=0, atol=1e-14)

    def test_interaction(self):
        effects = scoring.contributions(
            {"mod_A": 2.0, "mod_B": 3.0, "mod_AB": 6.0, "no_bit": 1.0}, "mod"
        )
        self.assertEqual(
            effects, {"group": 2.0, "local": 3.0, "interaction": 2.0, "jointExtra": 5.0}
        )

    def test_crossed_routing(self):
        # The bit sends the audit to group 1 and position 2, the baseline
        # to group 0 and position 1. Hold the raw observations constant.
        groups = []
        for i in range(4):
            p = np.zeros((121, 16))
            p[1:] = 1
            actions = {}
            for group, position, label in [(0, 1, "no_bit"), (1, 2, "x_value")]:
                actions[label] = (
                    np.full(121, float(i == group)),
                    np.tile(np.eye(16)[position], (121, 1)),
                )
            groups.append((p, actions))
        d = scoring.study.cross(groups)
        for label, which in (("no_bit", 0), ("x_B", 0), ("x_A", 1), ("x_AB", 1)):
            diff = (d["keep"] - d[label])[0, :, 0]
            np.testing.assert_allclose(diff, np.eye(4)[which] * 0.5 * 15 / 120)
