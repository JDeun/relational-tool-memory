"""R7745 synthetic checks with diagonal Gram matrices and distinct evidence."""

import unittest

import numpy as np
import rtm_repair_memorefitted_verify as audit


def _fixture():
    # Use distinct active left/right coordinates for the three sources.
    # Every design has one active joint coefficient and two side weights.
    pairs = ((1, 2, 1, 1), (0, 1, -1, 1), (2, 0, -1, -1))
    left = np.array([0.25, 0.125, 0.125])
    right = np.array([0.25, 0.375, 0.25])
    lraw, rraw = np.arctanh(2 * left) / 16, np.arctanh(2 * right) / 16
    label = np.empty((4, 1024), np.int8)
    signs = np.empty((4, 1024, 2), np.int8)
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for i, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            signs[w, i::8] = [1 - 2 * (a ^ lf), 1 - 2 * (b ^ rf)]
            label[w, i::8] = 1 - 2 * (a ^ b ^ lf ^ rf ^ rev)
    data, records = [], []
    for p in range(3):
        flip = np.ones(64)
        if p == 2:
            flip[:4] = -1
            flip[4:8] = 0
        phi = np.zeros((64, 2, 2, 2, 3))
        phi[:, :, 0, 0] = 1
        phi[:, :, 0, 1] = -1
        phi[:, 0, 1, 0, 1] = flip * lraw[p]
        phi[:, 1, 1, 0, 2] = rraw[p]
        data.append({"testPhi": phi, "oldPhi": phi[..., :2], "baseWidth": np.array(1)})
        rows = []
        for l, r, ls, rs in pairs[1:]:
            signal = np.zeros((4, 1024, 2, 6))
            signal[..., :3] = 13  # deliberately unrelated to the raw input bank
            signal[:, :, 0, 3 + l] = ls * lraw[p] * signs[:, :, 0] * np.repeat(flip, 16)
            signal[:, :, 1, 3 + r] = rs * rraw[p] * signs[:, :, 1]
            rows.append({"signals": signal})
        records.append(rows)

    def scalar(v):
        return 4096 * (v[0] + v[1]) / (4096 * (v[0] ** 2 + v[1] ** 2) + 0.1)

    joint = np.zeros((3, 3, 3))
    side = np.zeros((3, 3))
    margins = np.empty((3, 4, 1024, 3))
    groups = np.ones((3, 16, 3))
    groups[:, 0] = 0
    groups[:, 1] = 0.5
    for k, (l, r, ls, rs) in enumerate(pairs):
        joint[k, l, r] = ls * rs * scalar(left * right)
        side[k, l] = ls * scalar(left)
        side[k, r] = rs * scalar(right)
        scale = np.array(
            [
                scalar(left * right) * left[2] * right[2],
                scalar(left) * scalar(right) * left[2] * right[2],
                ls * rs * lraw[2] * rraw[2],
            ]
        )
        margins[k] = (label * np.repeat(flip, 16))[..., None] * scale
        if ls != rs:
            groups[k, :, 2] = 1 - groups[k, :, 2]
    z = {
        "joint": joint,
        "side": side,
        "margins": margins,
        "vote": np.sign(margins).astype(np.int8),
    }
    return data, records, z, {"groups": groups, "overall": groups.mean(1)}


class MemoRefittedVerify(unittest.TestCase):
    def test_all_coefficients_and_heldout_scores(self):
        data, records, z, y = _fixture()
        audit.verify(data, records, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(data, records, z, dict(y, groups=y["groups"][:, ::-1]))
        with self.assertRaises(AssertionError):
            audit.verify(data, records, dict(z, joint=z["joint"].swapaxes(1, 2)), y)
        with self.assertRaises(AssertionError):
            audit.verify(data, records, dict(z, side=-z["side"]), y)

    def test_test_panel_cannot_affect_fit(self):
        data, records, z, y = _fixture()
        records[-1][1]["signals"][:, :, 0, 3:] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(data, records, z, y)
        z["margins"][2] *= -1
        z["vote"][2] *= -1
        y["groups"][2] = 1 - y["groups"][2]
        y["overall"][2] = 1 - y["overall"][2]
        audit.verify(data, records, z, y)

    def test_use_both_training_panels_and_raw_bank(self):
        data, records, z, y = _fixture()
        with self.assertRaises(AssertionError):
            audit.verify(data, [records[0], records[0], records[2]], z, y)
        data[0]["testPhi"][:, 0, 1, 0] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(data, records, z, y)
        with self.assertRaises(ValueError):
            audit.verify(data[:2], records, z, y)

    def test_reject_wrong_orientation_and_altered_choice(self):
        data, records, z, y = _fixture()
        z["vote"][0, 1, 0, 0] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(data, records, z, y)
        z["vote"][0, 1, 0, 0] *= -1
        z["margins"][:, :, 1::2, 1] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(data, records, z, y)


if __name__ == "__main__":
    unittest.main()
