"""Synthetic paired corrections, losses and exact condition reconstruction."""

import unittest

import numpy as np
from rtm_repair_memofollowblock_agreement import (
    agreement,
    nearest_agreement,
    profile_identity,
)


def fixture():
    kind = np.tile(np.arange(8), 16)
    target = np.random.default_rng(94).integers(2, size=(128, 8))
    actions = np.broadcast_to(target[None, ..., None], (2, 128, 8, 23)).copy()
    # Model 0 rescues two rows in the same single-service sentence.
    actions[0, 2, :2, 11] ^= 1
    # It loses a different single-service sentence and a quantity sentence.
    actions[0, 5, 7, 0] ^= 1
    actions[0, 0, :3, 0] ^= 1
    # Both methods miss this sentence, for different reasons. One wrong
    # answer is shared, one is fixed and one is newly introduced.
    actions[0, 4, :2, 11] ^= 1
    actions[0, 4, 1:3, 0] ^= 1
    # Model 1 rescues a two-service sentence, with no single-service change.
    actions[1, 7, :, 11] ^= 1
    actions[..., 12] = actions[..., 11]
    actions[1, 6, 0, 12] ^= 1
    return actions, target, kind


class FollowAgreement(unittest.TestCase):
    def test_row_and_sentence_changes(self):
        actions, target, kind = fixture()
        z = agreement(actions, target, kind)
        expected = {
            "sentences": [[128, 64], [128, 64]],
            "rows": [[1024, 512], [1024, 512]],
            "lostRows": [[5, 2], [0, 0]],
            "rescuedRows": [[3, 3], [8, 0]],
            "lostSentences": [[2, 1], [0, 0]],
            "rescuedSentences": [[1, 1], [1, 0]],
            "rowMatches": [[1016, 507], [1016, 512]],
        }
        for field, values in expected.items():
            with self.subTest(field=field):
                np.testing.assert_array_equal(
                    z[field], np.array(values, dtype=np.int64), strict=True
                )
        np.testing.assert_array_equal(
            z["rowMatches"] + z["lostRows"] + z["rescuedRows"], z["rows"]
        )

    def test_label_free_nearest_and_shuffled_order(self):
        actions, target, kind = fixture()
        direct = nearest_agreement(actions, kind)
        np.testing.assert_array_equal(
            direct["nearestMatches"], [[1024, 512], [1023, 512]]
        )
        np.testing.assert_array_equal(
            direct["nearestIdentical"], [[True, True], [False, True]]
        )
        perm = np.random.default_rng(82).permutation(128)
        full = agreement(actions[:, perm], target[perm], kind[perm])
        for field, value in direct.items():
            np.testing.assert_array_equal(full[field], value)
        for field, value in agreement(actions, target, kind).items():
            np.testing.assert_array_equal(full[field], value)

    def test_signed_profile_identity(self):
        coefficients = profile_identity()
        self.assertEqual(coefficients.shape, (8, 4))
        np.testing.assert_array_equal(coefficients.T @ coefficients, 2 * np.eye(4))
        # Use a noncanonical state order to check the semantic signs of
        # the interaction and its complement independently of enumeration.
        s = np.array([5, 0, 4, 7, 6, 1, 3, 2])
        a, b, q = (s >> 1) & 1, s & 1, s >> 2
        basis = np.stack((2 * q - 1, 2 * a - 1, 2 * b - 1, (2 * a - 1) * (2 * b - 1)))
        truth = np.stack((q, 1 - q, a, 1 - a, b, 1 - b, 1 ^ a ^ b, a ^ b))
        np.testing.assert_array_equal(coefficients @ basis, 2 * truth - 1)

    def test_invalid_panels(self):
        actions, target, kind = fixture()
        with self.assertRaisesRegex(ValueError, "kinds"):
            nearest_agreement(actions, kind + 1)
        with self.assertRaisesRegex(ValueError, "actions"):
            agreement(actions[..., :12], target, kind)
        with self.assertRaisesRegex(ValueError, "target"):
            agreement(actions, target + 1, kind)
