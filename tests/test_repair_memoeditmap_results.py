"""Post-score audit of R7775, R7781 and R7784 with integer sign-sum distributions."""

import unittest

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS


def get(n):
    path = next(io.ROOT.glob(f"rtm-autoresearch-{n}-prefix-repair-*.json"))
    return io.load(path, PINS[n])


def validate(d, recorded):
    # Each difference is a dyadic rational. Count sums without building
    # the sign matrix, then compute the step-down adjustment including ties.
    raw = []
    for row in d.transpose(0, 2, 1).reshape(-1, 16):
        ticks = row * (2**24)
        np.testing.assert_array_equal(ticks, np.rint(ticks))
        counts = {0: 1}
        for x in ticks.astype(int):
            shift = {}
            for v, t in counts.items():
                for value in [v + x, v - x]:
                    shift[value] = shift.get(value, 0) + t
            counts = shift
        raw.append(
            sum(v for k, v in counts.items() if abs(k) >= abs(ticks.sum())) / 65536
        )
    p = np.array(raw)
    adj = [min(1, max(x * sum(p >= x) for x in p if x <= val)) for val in p]
    np.testing.assert_array_equal(np.array(adj).reshape(recorded.shape), recorded)


class Results(unittest.TestCase):
    def test_joint(self):
        x = get(7775)
        a = x["groups"]
        d = a[..., :1] - a[..., x["comparisons"]]
        validate(d, x["adjusted"])
        validate(a[..., :1] - a[..., 24:25], x["baselineAdjusted"])

    def test_individual(self):
        x = get(7781)
        a = x["groups"][..., 0]
        validate(a[..., :1] - a[..., 1:2], x["adjusted"])
        validate(a[..., :1] - a[..., [2, 4, 6]], x["againstDirect"])

    def test_check(self):
        x = get(7784)
        a = x["groups"][..., 0]
        validate(a[:, :, 0, 2:3] - a[:, :, 0, 1:2], x["adjusted"])
        validate(a[:, :, :1, 2] - a[:, :, 2:, 2], x["againstDirect"])

    def test_reported_agreement(self):
        v = get(7780)["vote"]
        self.assertEqual(v[..., 0].shape, (2, 4, 1024, 2))
        np.testing.assert_array_equal(v[..., 0], v[..., 4])
        np.testing.assert_array_equal(v[0, ..., 0], v[1, ..., 0])
