"""Synthetic R7718 controls for signed relation channels and answer order."""

import math
import unittest

import numpy as np
import rtm_repair_memochannel_verify as audit


def _fixture():
    # The first two left features cancel. The dot products use only the
    # second one, while the peak must favor the first in an absolute tie.
    signals = np.zeros((4, 1024, 2, 6), np.float32)
    signals[..., :3] = -3
    truth = np.empty((4, 1024), np.int8)
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for offset, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            left = 1 - 2 * (lf ^ a)
            right = 1 - 2 * (rf ^ b)
            signals[w, offset::8, 0, 3:] = [left / 4, -left / 4, left / 16]
            signals[w, offset::8, 1, 4] = right / 4
            truth[w, offset::8] = left * right * (1 - 2 * rev)
    signals[:, :64, 0, 3:] = 0
    opposite = signals.copy()
    opposite[:, :, 1, 3:] *= -1
    raw = [{"signals": signals}, {"signals": opposite}]
    ref = np.zeros((2, 4, 1024, 20), np.int8)
    ref[:, :, 64:, 15] = truth[:, 64:]
    hi, lo = math.tanh(4) / 2, math.tanh(1) / 2
    scale = np.array([1 / 64, hi * lo, -(hi**2), -1 / 16, hi**2])
    margin = np.array([1, -1])[:, None, None, None] * ref[..., 15, None] * scale
    z = {"margin": margin, "vote": np.sign(margin).astype(np.int8)}
    matching = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
    match = np.stack([matching, 1 - matching])
    groups = np.repeat(match[:, None], 16, axis=1)
    groups[:, 0] = 0.5
    y = {
        "overall": groups.mean(1),
        "groups": groups,
        "agreement": (15 * match + 1) / 16,
    }
    return raw, {"vote": ref}, z, y


class MemoChannelVerify(unittest.TestCase):
    def test_all_readouts_group_and_reference(self):
        raw, x, z, y = _fixture()
        audit.verify(raw, x, z, y)
        raw[0]["signals"][..., :3] = 52
        audit.verify(raw, x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(raw, x, z, dict(y, agreement=y["overall"]))
        x["vote"][0, 0, 0, 15] = 1
        with self.assertRaises(AssertionError):
            audit.verify(raw, x, z, y)

    def test_saturating_transform_can_reverse_the_sum(self):
        raw, _, _, _ = _fixture()
        r = raw[0]["signals"]
        r[0, :2, 0, 3:] = [0.25, -0.0625, -0.0625]
        r[0, :2, 1, 3:] = [0.125, 0, 0]
        vote = audit.decisions(raw)["vote"]
        np.testing.assert_array_equal(vote[0, 0, 0], [1, -1, 1, 1, 1])
        np.testing.assert_array_equal(vote[0, 0, 1], -vote[0, 0, 0])
        # Distinct raw absolute values both saturate to 0.5. The peak
        # tie-break operates on the saturated values, in original order.
        r[0, 0, 0, 3:] = [-2, 3, 0]
        self.assertEqual(audit.decisions(raw)["vote"][0, 0, 0, 4], -1)

    def test_cutoff_is_inclusive_and_per_display(self):
        raw, _, _, _ = _fixture()
        signals = raw[0]["signals"].astype(float)
        raw[0]["signals"] = signals
        signals[0, :2, 0, 3:] = [1e-12, 0, 0]
        signals[0, :2, 1, 3:] = [1, 0, 0]
        signals[0, 1, 0, 3] = np.nextafter(1e-12, 1.0)
        vote = audit.decisions(raw)["vote"]
        np.testing.assert_array_equal(vote[0, 0, 0], [0, 1, 1, 0, 1])
        np.testing.assert_array_equal(vote[0, 0, 1], [-1] * 5)

    def test_reject_malformed_inputs_and_altered_policy(self):
        raw, x, z, y = _fixture()
        with self.assertRaises(ValueError):
            audit.verify(raw[:1], x, z, y)
        with self.assertRaises(ValueError):
            audit.verify(raw, {"vote": x["vote"][..., :15]}, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(raw, x, dict(z, vote=-z["vote"]), y)
        with self.assertRaises(AssertionError):
            audit.verify(raw, x, dict(z, margin=0.5 * z["margin"]), y)


if __name__ == "__main__":
    unittest.main()
