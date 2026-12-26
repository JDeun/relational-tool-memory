"""Analytic checks for a single informative slot and noisy rechecks."""

import unittest

import numpy as np
import rtm_repair_memomix_verify as check


def _panel():
    i, j = np.indices((13, 13)).reshape(2, -1)
    return {
        "margins": np.zeros((2, 3, 64, 2, 2, 2, 17)),
        "vote": np.zeros((2, 3, 64, 2, 2, 2, 17), np.int8),
        "rates": np.asarray(check._RATES) / 20,
        "profile": np.where(abs(i - j) < 2, 1, 2 * (j > i)),
    }


def _difference(e, q):
    # Difference in errors for two independent sets of twelve audits.
    step = ((1 - e) * q, (1 - e) * (1 - q) + e * q, e * (1 - q))
    prob = [1]
    for _ in range(12):
        prob = np.convolve(prob, step)
    return prob


def _one_slot(q):
    # An uninformative slot receives half of all calls. When margins are
    # +1 and -1, the weighted rule and the audit rule differ only at ties.
    keep = 0.79
    replace = (keep + 1 - q) / 2
    audit = keep
    tie = 0
    for e in (0.25, 0.10, 0.45, 0.05, 0.20):
        diff = _difference(e, q)
        audit += (e - q) * diff[13:].sum() / 10
        tie += (e - q) * diff[12] / 20
    return np.array([audit + tie, audit, (keep + replace) / 2, replace, keep])


class MarginMix(unittest.TestCase):
    def test_single_slot(self):
        panels = [_panel(), _panel()]
        groups = np.full((2, 2, 16, 4, 17, 5), 0.5)
        expected = np.stack([_one_slot(q) for q in (0, 0.10, 0.25, 0.45)])
        for p, slot in enumerate(np.indices((2, 2))):
            m = panels[p]["margins"]
            m[p, :, 4:8, :, :, :, p] = 1 - 2 * slot
            m[p, :, 4:8, :, :, :, 16] = 2 * slot - 1
            panels[p]["vote"] = np.sign(m).astype(np.int8)
            groups[p, p, 1, :, p] = expected
            groups[p, p, 1, :, 16] = 1 - expected
        y = {"groups": groups, "summary": groups.mean((2, 3))}
        check.verify(panels, y)

    def test_replacement_preserves_original_trust(self):
        panels = [_panel(), _panel()]
        # Only the profile with two or more excess past errors votes.
        # It reads the recent record. The other two profiles tie.
        x = panels[0]
        x["margins"][0, 0, ..., 0] = [1, -1]
        x["vote"] = np.sign(x["margins"]).astype(np.int8)
        groups = check._groups(panels)
        expected = np.full((4, 2), 0.5)
        for e, f in np.asarray(check._RATES) / 20:
            p = _difference(e, f)[14:].sum() / 5
            q = np.asarray(check._ERRORS) / 20
            expected[:, 0] += p * (0.5 - (f + q) / 2)
            expected[:, 1] += p * (0.5 - f)
        np.testing.assert_allclose(
            groups[0, 0, 0, :, 0, 3:], expected, atol=1e-12, rtol=0
        )

    def test_tolerance_after_normalization(self):
        mass = np.zeros((4, 13, 13))
        mass[:, 0, 0] = 1
        before = np.array([0.0, 0.0, -1.0])
        after = np.array([1.9e-12, 2.1e-12, 1.0])
        result = check._sum(before, after, mass)[0]
        np.testing.assert_array_equal(
            result, [[0, 0, 0, 1, 0], [1, 0, 1, 1, 0], [0, -1, 0, 1, -1]]
        )

    def test_margin_magnitude_can_override_audit(self):
        mass = np.zeros((4, 13, 13))
        mass[:, 2, 1] = 1
        result = check._sum(np.array([-2.0]), np.array([1.0]), mass)
        # The 22:36 weights keep the stronger old margin. Fresh has one
        # fewer audit error and wins under the hard audit comparator.
        np.testing.assert_array_equal(result[0, 0], [-1, 1, -1, 1, -1])

    def test_zero_margins_and_rejected_inputs(self):
        panels = [_panel(), _panel()]
        groups = np.full((2, 2, 16, 4, 17, 5), 0.5)
        y = {"groups": groups, "summary": groups.mean((2, 3))}
        check.verify(panels, y)
        y["summary"][0, 1, 3, 2] = 0.4
        with self.assertRaises(AssertionError):
            check.verify(panels, y)
        panels[1]["margins"][0, 0, 0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            check._groups(panels)


if __name__ == "__main__":
    unittest.main()
