"""R7724 synthetic old-panel fits and held-out display controls."""

import unittest

import numpy as np
import rtm_repair_memoselective_verify as audit
from test_repair_memopolar_verify import _fixture as polar_fixture


def _fixture():
    d, raw = polar_fixture()
    signs = np.empty((4, 1024), np.int8)
    signals = np.zeros((4, 1024, 2, 6))
    signals[..., :3] = 30
    u = np.arctanh(0.5) / 16
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for k, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            left = 1 - 2 * (a ^ lf)
            right = 1 - 2 * (b ^ rf)
            signs[w, k::8] = left * right * (1 - 2 * rev)
            signals[w, k::8, 0, 5] = left * u
            signals[w, k::8, 1, 3] = right * u
    old = []
    kernels = np.zeros((2, 2, 3, 3))
    margins = np.zeros((2, 4, 1024, 24))
    vote = np.empty(margins.shape, np.int8)
    for m, s in enumerate((1, -1)):
        # Only (2,0) is active in training. Its magnitude is 1/16.
        g = np.zeros((4, 25, 1024, 2), np.float32)
        g[:, 16:20, :, 0] = (
            2 * s * signs[:, None] * np.array([1, -1, -1, 1])[None, :, None]
        )
        old.append({"signals": signals, "logits": g})
        kernels[m, :, 2, 0] = np.array([512 * s, 256]) / 16.1
        r = raw[m]
        extra = np.zeros((4, 4, 1024, 2), np.float32)
        extra[..., 1] = s * signs[:, None] * np.array([1, -1, -1, 1])[None, :, None]
        r["logits"] = np.concatenate([r["logits"], extra], 1)
        # Only the test set has an opposing feature, so the two dot
        # products conflict with the two peaks and the summed evidence.
        r["signals"] = signals.copy()
        r["signals"][:, :, 0, 3] = -0.5 * signals[:, :, 0, 5]
        r["signals"][:, :64, 0, 3:] = 0
        margins[m, :, :, 18:20] = signs[..., None] * np.array([32 * s, 16]) / 16.1
        margins[m, :, :64, 18:20] = 0
        t = signs
        vote[m] = np.stack(
            [
                s * t,
                s * t,
                s + 0 * t,
                s * t,
                -s + 0 * t,
                s + 0 * t,
                s + 0 * t,
                s + 0 * t,
                s * t,
                -s * t,
                s * t,
                -t,
                t,
                s * t,
                -s * t,
                0 * t,
                s * t,
                -s * t,
                s * t,
                t,
                t,
                -t,
                -t,
                t,
            ],
            -1,
        )
        vote[m, :, :64, 18:] = 0
    first = np.array(
        [
            1,
            1,
            0.5,
            1,
            0.5,
            0.5,
            0.5,
            0.5,
            1,
            0,
            1,
            0,
            1,
            1,
            0,
            0.5,
            1,
            0,
            1,
            1,
            1,
            0,
            0,
            1,
        ]
    )
    second = 1 - first
    second[11:13] = first[11:13]
    second[19:] = first[19:]
    groups = np.repeat(np.stack([first, second])[:, None], 16, 1)
    groups[:, 0, 18:] = 0.5
    overall = groups.mean(1)
    y = {
        "overall": overall,
        "groups": groups,
        "language": np.stack([overall, overall], 1),
        "domain": np.stack([groups[:, :8].mean(1), groups[:, 8:].mean(1)], 1),
    }
    return d, old, raw, {"vote": vote, "kernel": kernels, "margins": margins}, y


class MemoSelectiveVerify(unittest.TestCase):
    def test_all_twenty_four_and_domains(self):
        d, old, raw, z, y = _fixture()
        audit.verify(d, old, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, old, raw, z, dict(y, domain=y["domain"][:, ::-1]))
        z["vote"][0, 2, 4, 17] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, old, raw, z, y)

    def test_new_panel_changes_predictions_but_cannot_train_the_kernel(self):
        d, old, raw, z, y = _fixture()
        raw[0]["signals"][:, :, 0, 3:] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, old, raw, z, y)
        z["margins"][0, ..., 18:20] *= -1
        updated = audit.decisions(d, old, raw, z)
        np.testing.assert_array_equal(updated[0, ..., 18:], -z["vote"][0, ..., 18:])
        np.testing.assert_array_equal(updated[1], z["vote"][1])
        np.testing.assert_array_equal(updated[0, ..., :18], z["vote"][0, ..., :18])

    def test_reject_changed_fit_or_margin_and_invalid_inputs(self):
        d, old, raw, z, y = _fixture()
        with self.assertRaises(ValueError):
            audit.verify(d, old[:1], raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, old, raw, dict(z, kernel=z["kernel"].swapaxes(2, 3)), y)
        z["margins"][1, 0, 88, 19] += 2e-8
        with self.assertRaises(AssertionError):
            audit.verify(d, old, raw, z, y)

    def test_extra_symmetric_trace_retains_each_display(self):
        d, old, raw, z, _ = _fixture()
        g = raw[0]["logits"]
        g[0, 25:29, 8, 1] = [3e-12, 0, 0, 0]
        vote = audit.decisions(d, old, raw, z)
        self.assertEqual(vote[0, 0, 8, 17], 0)
        self.assertEqual(np.count_nonzero(vote != z["vote"]), 1)
        y = audit.recount(vote)
        self.assertEqual(y["language"][0, 0, 17], 0)
        self.assertEqual(y["language"][0, 1, 17], 0.5 / 2048)


if __name__ == "__main__":
    unittest.main()
