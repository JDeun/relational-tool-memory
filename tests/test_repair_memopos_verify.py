import unittest

import numpy as np
import rtm_repair_memopos_verify as verify


def synthetic():
    gate = np.tile(np.eye(2, dtype=bool), (2, 32, 2, 1, 1))
    old = np.tile(np.eye(2), (32, 3, 1, 1))
    new = np.pad(old, ((0, 0), (0, 0), (0, 0), (0, 1)))
    # On the position items, the old two query options are indistinguishable.
    old[:16, 2, 1] = old[:16, 2, 0]
    d = {"gate": gate, "oldPhi": old, "testPhi": new}
    logits = np.zeros((13, 2, 1024, 2), dtype=np.float32)
    a = logits.reshape(13, 2, 32, 2, 2, 2, 2, 2, 2)
    # The strong neutral slip preference masks the smaller change in raw logits.
    a[0, ..., 0] = np.array([4, -4])[:, None] * [1, -1]
    direction = np.array([1, -1]).reshape(2, 1, 1, 1, 1, 1, 1) * [1, -1]
    a[1, ..., 0] = a[0, ..., 0] + direction
    a[2] = a[1]
    a[2, :, :16] = a[0, :, :16]
    a[3] = a[0]
    a[4, ..., 0] = -direction
    a[7] = a[1]
    return d, [
        {
            "logits": logits.copy(),
            "scaledLogits": logits[2].copy(),
            "native": logits[0, 0].copy(),
            "trainError": np.zeros(384),
            "replayError": np.zeros(1024),
        }
        for _ in range(2)
    ]


class MemoPosVerify(unittest.TestCase):
    def test_delta_and_absolute_paths(self):
        z = verify.decisions(*synthetic())
        self.assertEqual(z["paths"].shape, (2, 32, 2, 2, 2, 2, 2, 7))
        np.testing.assert_array_equal(
            z["paths"][0, 0, 0, 0, 0, 0],
            [[1, 1, 0, 0, 1, -1, 0], [-1, 1, 0, 0, -1, 1, 0]],
        )
        np.testing.assert_array_equal(
            z["votes"][1, 31, 1, 1, 1, 1],
            [[1, -1, 1, 1, 1, -1, 0], [-1, -1, -1, -1, -1, 1, 0]],
        )
        np.testing.assert_array_equal(z["votes"][:, :, :, 1, 0, 0], 1)
        np.testing.assert_array_equal(z["votes"][:, :, :, 0, 1, 1], -1)

    def test_conditional_accuracy_and_function_domains(self):
        y = verify.rebuild(verify.decisions(*synthetic()))
        np.testing.assert_array_equal(
            y["accuracy"], [[1, 0.75, 0.875, 0.875, 1, 0.5, 0.75]] * 2
        )
        np.testing.assert_array_equal(
            y["byDomain"][:, 0], [[1, 0.5, 0.5, 0.5, 1, 0, 0.5]] * 2
        )
        np.testing.assert_array_equal(
            y["byDomain"][:, 1], [[1, 0.5, 1, 1, 1, 0, 0.5]] * 2
        )
        # Three successful position tests and a separate family of twelve.
        np.testing.assert_array_equal(y["positionHolm"], 6 / 2**16)
        np.testing.assert_array_equal(y["adjusted"][:, 3], 1)
        np.testing.assert_array_equal(y["adjusted"][:, [0, 1, 2, 4, 5]], 24 / 2**16)
        np.testing.assert_array_equal(y["scaled"], [[0.5, 1]] * 2)
        np.testing.assert_array_equal(y["positionValid"], True)
        np.testing.assert_array_equal(y["positionChange"], [[0.5, 0]] * 3)
        np.testing.assert_array_equal(y["good"][:, 3], False)
        np.testing.assert_array_equal(y["unique"], False)

    def test_language_and_transfer_gates(self):
        z = verify.decisions(*synthetic())
        z["votes"][..., 1:] = 0
        z["votes"][0, :, 1, ..., 0] = 0
        z["paths"][0, 16:, ..., 0] *= -1
        y = verify.rebuild(z)
        np.testing.assert_array_equal(y["language"][..., 0], [[1, 0.5], [1, 1]])
        np.testing.assert_array_equal(y["unique"], [False, True])
        np.testing.assert_array_equal(y["positionValid"], [True, False, True])

    def test_restoration_and_scaled_control(self):
        d, raw = synthetic()
        r = raw[0]
        r["logits"][1, 0, :2] = r["logits"][0, 0, :2]
        r["logits"][7] = r["logits"][1]
        r["logits"][7, 0, 0, 1] = 1e-6
        with self.assertRaisesRegex(ValueError, "Restoration"):
            verify.decisions(d, raw)
        r["logits"][7] = r["logits"][1]
        r["scaledLogits"][0, 0, 1] = 1.0
        with self.assertRaisesRegex(ValueError, "Equal candidate"):
            verify.decisions(d, raw)
        r["scaledLogits"] = r["scaledLogits"][0]
        with self.assertRaisesRegex(ValueError, "scaled control"):
            verify.decisions(d, raw)

    def test_replay_limits(self):
        d, raw = synthetic()
        r = raw[0]
        r["replayError"][0] = 0.003
        r["trainError"][0] = 0.002
        np.testing.assert_array_equal(
            verify.decisions(d, raw)["stats"][0], [0.002, 0.003, 0, 0]
        )
        r["native"][0, 0] += 0.004
        with self.assertRaisesRegex(ValueError, "drift"):
            verify.decisions(d, raw)

    def test_wrong_source_does_not_change_position_contrasts(self):
        d, raw = synthetic()
        d["gate"][1] = False
        y = verify.rebuild(verify.decisions(d, raw))
        np.testing.assert_array_equal(y["accuracy"][1], 0.75)
        np.testing.assert_array_equal(y["adjusted"][1], 1)
        np.testing.assert_array_equal(y["byDomain"][1], y["byDomain"][0])
        np.testing.assert_array_equal(y["positionHolm"], 6 / 2**16)

    def test_paired_style_cancellation(self):
        z = verify.decisions(*synthetic())
        # Opposite whole-item changes cancel within each style.
        z["votes"][:, :16, ..., 2] = z["votes"][:, :16, ..., 1]
        z["votes"][:, 16:, ..., 0] = z["votes"][:, 16:, ..., 1]
        y = verify.rebuild(z)
        np.testing.assert_array_equal(y["adjusted"][:, 1], 1)
        np.testing.assert_array_equal(y["positionHolm"], 6 / 2**16)

    def test_two_sided_signs_and_holm_order(self):
        d = np.zeros((3, 16), dtype=np.int64)
        d[0, :4] = -32
        d[1, :8] = 128
        np.testing.assert_array_equal(verify._adjusted(d), [4 / 16, 6 / 256, 1])
        np.testing.assert_array_equal(
            verify._vote(np.array([1e-12, -1e-12, 1.1e-12, -1.1e-12])), [0, 0, 1, -1]
        )

    def test_invalid_fields(self):
        d, raw = synthetic()
        with self.assertRaises(ValueError):
            verify.decisions({**d, "gate": d["gate"].astype(int)}, raw)
        with self.assertRaises(ValueError):
            verify.decisions({**d, "testPhi": d["testPhi"][:, :2]}, raw)
        raw[0]["logits"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            verify.decisions(d, raw)
