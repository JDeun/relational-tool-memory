"""Synthetic cases for R7601. No model calls or experiment artifacts."""

import unittest

import numpy as np
import rtm_repair_memofit_verify as audit
from test_repair_memosigned_verify import fixture


class MemoFitVerify(unittest.TestCase):
    def test_actions_use_observed_rule_and_sign(self):
        d, raw = fixture()
        phi = audit._features(d)
        v = audit._actions(phi, raw)
        np.testing.assert_array_equal(
            v[0, 0, 0, 0, 1],
            [
                [0, -1, -1, -1, 0, 1],
                [1, -1, -1, -1, 1, 1],
                [-1, -1, -1, -1, -1, 1],
                [1, -1, 0, -1, 1, 1],
                [-1, 0, -1, 0, -1, 1],
            ],
        )
        # A single first-record display affects both assignments of the
        # unused second record, for one item, model and condition only.
        item, lang, role, slip = 7, 1, 0, 1
        line = 32 * item + 16 * lang + 12 * role + 2 * slip
        raw[1]["logits"][6, 0, 0, 0, line, 0] -= 2
        after = audit._actions(phi, raw)
        np.testing.assert_array_equal(
            np.argwhere(after != v), [[1, item, 5, 0, b, 3, 0] for b in (0, 1)]
        )

    def test_strict_ratio_and_mean_ties(self):
        fit = np.zeros((32, 2, 2))
        fit[:, 0] = [1, -0.25]
        fit[:, 1] = [-0.5, 0.125]
        gate, weighted = audit._gate(fit, audit._joint())
        np.testing.assert_array_equal(
            gate[0, 0], [[[0, 0, 0], [3, 0, 3]], [[0, 0, 0], [0, 0, 0]]]
        )
        np.testing.assert_array_equal(weighted[0, 0], [[1, 1], [-1, -1]])
        fit[:, 0, 0] = 1.00000000001
        gate, _ = audit._gate(fit, audit._joint())
        np.testing.assert_array_equal(gate[0, 0, 0, 0], [3, 0, 3])
        fit.fill(0)
        gate, weighted = audit._gate(fit, audit._joint())
        np.testing.assert_array_equal(gate[..., 0], gate[..., 1])
        np.testing.assert_array_equal(gate[..., 0], gate[..., 2])
        self.assertFalse(weighted.any())

    def test_posterior_can_change_the_stronger_source(self):
        # With one source always correct and the other wrong one third of
        # the time, reliability multipliers are 1 and 1/3 respectively.
        joint = np.zeros((3, 3, 3, 3, 2, 2, 2), np.int64)
        joint[..., 0, 0] = 2
        joint[..., 0, 1] = 1
        fit = np.ones((32, 2, 2))
        fit[:, 1] = -1
        gate, weighted = audit._gate(fit, joint)
        self.assertTrue((gate == [3, 1, 1]).all())
        np.testing.assert_array_equal(weighted, 1)
        opposite, negative = audit._gate(fit, joint.swapaxes(-1, -2))
        self.assertTrue((opposite == [4, 2, 2]).all())
        np.testing.assert_array_equal(negative, -1)

    def test_integration_and_matched_direct_read(self):
        d, raw = fixture()
        z, y = audit.rebuild(d, raw)
        expected, conflict = y["expected"], y["conflict"]
        np.testing.assert_allclose(expected[..., 3:6], 0.81)
        np.testing.assert_allclose(conflict[..., 3:6], 0.5)
        np.testing.assert_array_equal(expected[..., 0], expected[..., 9])
        np.testing.assert_array_equal(expected[..., 1], expected[..., 10])
        np.testing.assert_array_equal(expected[..., 1], expected[..., 2])
        np.testing.assert_allclose(expected[..., 12:], 0.5)
        np.testing.assert_allclose(expected[..., :6], 0.645 + 0.33 * conflict[..., :6])
        np.testing.assert_array_equal(
            y["mix"], (0.75 * expected[:, 0] + 0.25 * expected[:, 1])
        )
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, conflict=expected))
        z["gate"][0, 0, 0, 0, 1] = 2
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, y)

    def test_holdout_and_unobserved_response(self):
        d, raw = fixture()
        z, y = audit.rebuild(d, raw)
        d["testPhi"][3, 0, 1] = 0
        z2, _ = audit.rebuild(d, raw)
        np.testing.assert_array_equal(z["gate"][:, :, 0], z2["gate"][:, :, 0])
        np.testing.assert_array_equal(
            z["actions"][:, :, :, 0], z2["actions"][:, :, :, 0]
        )
        self.assertTrue((z["gate"][:, 3, 1] != z2["gate"][:, 3, 1]).any())
        # One of the 256 contexts with both truths, repeated in seven folds.
        raw[0]["logits"][6, :, 0, :, 0:2] = raw[0]["off"][0:2]
        _, new = audit.rebuild(d, raw)
        np.testing.assert_allclose(
            y["expected"][0, :, 3] - new["expected"][0, :, 3], 0.31 / 256
        )

    def test_no_unobserved_truth_effect(self):
        d, raw = fixture()
        raw[0]["logits"][5, 1, 0, 0, 0, 0] += 4
        with self.assertRaises(AssertionError):
            audit.rebuild(d, raw)


if __name__ == "__main__":
    unittest.main()
