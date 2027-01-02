"""Synthetic validation of independent rule-profile and clarification replay."""

import unittest

import numpy as np
from rtm_repair_memodispute_replay import replay

SIGNS = np.array(
    [
        [-1, -1, -1, -1, 1, 1, 1, 1],
        [-1, -1, 1, 1, -1, -1, 1, 1],
        [-1, 1, -1, 1, -1, 1, -1, 1],
        [1, -1, -1, 1, 1, -1, -1, 1],
    ]
)
PROFILES = np.tile(np.r_[np.eye(4), -np.eye(4)], (16, 1))
TABLE = ((PROFILES @ SIGNS + 1) / 2).astype(np.uint8)


def fixture():
    rng = np.random.default_rng(347)
    order = np.stack([rng.permutation(8) for _ in range(256)])
    main, partner = rng.integers(2, size=(2, 256, 8))
    bits = np.stack(
        (main, main ^ (order // 2 % 2), partner, partner ^ (order % 2), order // 4),
        axis=-1,
    )
    train = np.take_along_axis(TABLE, order[:128], axis=1)
    return rng.normal(size=(256, 13)), bits, train, order


class DisputeReplayTest(unittest.TestCase):
    def test_both_replies_restrict_the_same_prior(self):
        emb, bits, train, order = fixture()
        z = replay(emb, bits, train)
        np.testing.assert_array_equal(z["states"], order[128:])
        self.assertEqual(z["weights"].shape, (128, 3, 128))
        self.assertEqual(z["coeff"].shape, (128, 3, 4))
        self.assertEqual(z["weights"].dtype, np.float64)
        self.assertEqual(z["nearest"].dtype, np.float64)
        np.testing.assert_allclose(z["weights"].sum(axis=-1), 1)
        # Reference uses conventional norms on well-scaled synthetic vectors.
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        x -= x[:128].mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for i in (0, 2, 69, 127):
            score = x[:128] @ x[i + 128]
            mass = np.exp(16 * score)
            prior = mass / mass.sum()
            distance = [abs(prior[TABLE[:, s] == 1].sum() - 0.5) for s in range(8)]
            chosen = next(
                s for s, d in enumerate(distance) if d <= min(distance) + 1e-12
            )
            self.assertEqual(z["choice"][i], chosen)
            np.testing.assert_allclose(z["weights"][i, 0], prior)
            np.testing.assert_array_equal(z["nearest"][i], PROFILES[score.argmax()])
            for answer in (0, 1):
                keep = TABLE[:, chosen] == answer
                expected = np.zeros(128)
                expected[keep] = mass[keep] / mass[keep].sum()
                np.testing.assert_allclose(z["weights"][i, answer + 1], expected)
                np.testing.assert_allclose(
                    z["coeff"][i, answer + 1], expected @ PROFILES, atol=1e-13
                )
                self.assertAlmostEqual(
                    z["coeff"][i, answer + 1] @ SIGNS[:, chosen], 2 * answer - 1
                )

    def test_ambiguous_state_and_first_nearest_within_tolerance(self):
        _, bits, train, _ = fixture()
        emb = np.zeros((256, 2))
        # The first two rules (quantity and main change) first disagree on
        # canonical state 2. The exact nearest is row 1 but row 0 is within tolerance.
        emb[0] = [1, 1e-6]
        emb[1] = [1, 0]
        emb[4:6] = -emb[:2]
        emb[128:] = [1, 0]
        z = replay(emb, bits, train)
        np.testing.assert_array_equal(z["choice"], 2)
        np.testing.assert_array_equal(z["nearest"], np.tile(PROFILES[0], (128, 1)))
        self.assertGreater(z["weights"][0, 0, 1], z["weights"][0, 0, 0])

    def test_zero_vectors_and_test_isolation(self):
        emb, bits, train, _ = fixture()
        for val in (0, 1):
            z = replay(np.full_like(emb, val, dtype=np.float32), bits, train)
            np.testing.assert_array_equal(z["choice"], 0)
            np.testing.assert_array_equal(z["weights"][:, 0], 1 / 128)
            np.testing.assert_array_equal(z["coeff"][:, 0], 0)
        original = replay(emb, bits, train)
        emb[-1] = 1e300
        permuted = replay(emb, bits[:, ::-1], train[:, ::-1])
        for key in ("choice", "weights", "coeff", "nearest"):
            np.testing.assert_array_equal(permuted[key][:-1], original[key][:-1])
        np.testing.assert_array_equal(permuted["states"], original["states"][:, ::-1])

    def test_invalid_profiles_and_state_coverage(self):
        emb, bits, train, _ = fixture()
        missing = train.copy()
        missing[::8] ^= 1
        with self.assertRaisesRegex(ValueError, "eight training rules"):
            replay(emb, bits, missing)
        invalid = train.copy()
        invalid[0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "signed rule"):
            replay(emb, bits, invalid)
        with self.assertRaisesRegex(ValueError, "train"):
            replay(emb, bits, np.tile(train, (2, 1)))
        bits[-1, 0] = bits[-1, 1]
        with self.assertRaisesRegex(ValueError, "states"):
            replay(emb, bits, train)
        emb[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "embeddings"):
            replay(emb, bits, train)
