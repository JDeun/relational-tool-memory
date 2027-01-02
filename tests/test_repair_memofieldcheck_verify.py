"""R7812. Synthetic drift, audit allocation, independent ties and wraparound."""

import unittest

import numpy as np
import rtm_repair_memofieldcheck_verify as v


def _trace():
    margins = np.empty((2, 64, 2, 2, 3))
    margins[:] = np.array([1.0, -1.0])[:, None]
    return {
        "margins": margins,
        "vote": np.sign(margins).astype(np.int8),
        "order": np.zeros((2, 64, 2, 2, 2, 3), dtype=np.int8),
        "output": np.tile(np.array([1, -1], dtype=np.int8), (64, 1)),
    }


def _summary(groups):
    return {"groups": groups, "overall": groups.mean(1)}


def _perfect():
    # Perfect initial assignment. Drift is the only cause of reading stale data.
    groups = np.empty((2, 16, 3, 3, 5, 4))
    for d, p in enumerate((0, 0.25, 0.5)):
        keep = 1 - p
        for policy, (mean, joint) in enumerate(
            [(keep, keep**2)] + [(1 - p / 2, keep)] * 3 + [(1.0, 1.0)]
        ):
            groups[:, :, d, :, policy, :] = (mean, joint, mean, joint)
    return _summary(groups)


class FieldCheckVerifyTest(unittest.TestCase):
    def test_drift_with_exact_mapping(self):
        z, y = _trace(), _perfect()
        result = v.verify(z, y)
        self.assertEqual(result.keys(), y.keys())
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])

    def test_weak_record_wrong_alternating_by_task(self):
        z, y = _trace(), _perfect()
        z["margins"][1, :4:2, :, :, 2] *= -0.25
        z["vote"][1, :4:2, :, :, 2] *= -1
        z["order"][1, :4:2, :, :, :, 2] = 1
        z["order"][1, 1:4:2, :, :, :, 2] = -1
        for d, p in enumerate((0, 0.25, 0.5)):
            pairs = [
                (0.5, p * (1 - p)),
                (0.75, 0.5),
                (1 - p / 2, 1 - p),
                ((1 + p) / 2, p),
                (1, 1),
            ]
            y["groups"][1, 0, d, 2] = np.tile(pairs, (1, 2))
        v.verify(z, _summary(y["groups"]))

    def test_independent_ties_and_output_reversal(self):
        z = _trace()
        z["margins"].fill(0.0)
        z["vote"].fill(0)
        z["output"][:4] = 0
        z["output"][4:8] *= -1
        # Equal initial guesses make version recovery independent of drift.
        reference = _perfect()["groups"]
        groups = np.repeat(reference[:, :, 2:3], 3, axis=2)
        groups[:, 0, ..., 2:] = (0.5, 0.25)
        # A reversed mapping rewards stale records. A single audit already
        # guarantees that both output predictions cannot be correct.
        groups[:, 1, ..., 0, 2:] = (0.5, 0.25)
        groups[:, 1, ..., 1:4, 2:] = (0.25, 0.0)
        groups[:, 1, ..., 4, 2:] = 0.0
        v.verify(z, _summary(groups))

    def test_request_order_wraps_within_family(self):
        z = _trace()
        m = z["margins"]
        m[0, 0, 1, :, 2] = (-3, 7)
        m[0, 3, 1, :, 2] = (3, -4)
        m[0, 4, 1, :, 2] = (1, -2)
        order = v._priority(m)
        np.testing.assert_array_equal(order[0, 3, 1, :, :, 2], [[0, 1], [-1, 1]])
        np.testing.assert_array_equal(order[0, 3, 0], 0)
        np.testing.assert_array_equal(order[1], 0)
        with self.assertRaises(AssertionError):
            v.verify(z, _perfect())

    def test_invalid_votes_and_changed_scores(self):
        for key in ("vote", "output"):
            z = _trace()
            z[key].flat[0] = 2
            with self.assertRaises(ValueError):
                v.verify(z, _perfect())
        for key in ("groups", "overall"):
            y = _perfect()
            y[key].flat[0] -= 0.01
            with self.assertRaises(AssertionError):
                v.verify(_trace(), y)
