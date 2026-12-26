"""Synthetic R7703 trajectories and direct reference scoring."""

import unittest

import numpy as np
import rtm_repair_memoretest_verify as v
from test_repair_memocaution_verify import _reference


def _fixture():
    rng = np.random.default_rng(7703)
    start = rng.integers(2, size=(49, 8, 2), dtype=np.int8)
    masks = np.empty((49, 8, 64), np.int8)
    for batch, p in enumerate((0.1, 0.2, 0.35, 0.05, 0.15, 0.3, 0.4)):
        paths = [
            [p] * 64,
            [p * p] * 64,
            [0.0] * 64,
            [p] * 32 + [p * p] * 32,
            [p] * 24 + [0.0] * 24 + [p] * 16,
            ([p] * 8 + [p * p] * 8) * 4,
            [(p * p + p) / 2] * 64,
        ]
        for j, law in enumerate(paths):
            for t, c in enumerate(law):
                masks[7 * batch + j, :, t] = rng.choice(
                    4, size=8, p=(1 - 2 * p + c, p - c, p - c, c)
                )
    moves = np.stack((masks >> 1, masks % 2), axis=-1)
    truth = start[:, :, None] ^ np.bitwise_xor.accumulate(moves, axis=2)
    seen = np.where(np.arange(64) % 2, truth[..., 1], truth[..., 0])
    pick = _reference(start, seen)
    hit = np.all(truth[..., None, :] == pick, axis=-1)
    score = hit.mean(axis=(1, 2))
    relative = score - score[:, 2:3]
    # Stable synthetic observations are repeated to exercise the full
    # contract. This fixture is not used to estimate uncertainty.
    z = {
        k: np.tile(value, (1, 64, *([1] * (value.ndim - 2))))
        for k, value in (
            ("start", start),
            ("seen", seen),
            ("truth", truth),
            ("pick", pick),
        )
    }
    vote = np.zeros((2, 4, 1024, 20), np.int8)
    for row, (_, _, lf, rf, rev) in enumerate(np.ndindex(64, 2, 2, 2, 2)):
        for w, (l, r) in enumerate(np.ndindex(2, 2)):
            sign = 1 if (lf ^ rf ^ rev ^ l ^ r) == 0 else -1
            vote[0, w, row, 0] = sign
            vote[1, w, row, 0] = -sign
            if w == 3:
                vote[:, w, row, 19] = sign
    response = np.full((49, 5, 2, 20), 0.5)
    response[:, :, 0, 0] = score
    response[:, :, 1, 0] = 1 - score
    response[:, :, :, 19] = (0.5 + ((hit - 0.5) * pick.all(-1)).mean(axis=(1, 2)))[
        :, :, None
    ]
    gain = hit.mean(2)
    return (
        {"vote": vote},
        z,
        {
            "restore": hit.mean(1),
            "response": response,
            "pathGain": np.tile(gain[:, :, 3] - gain[:, :, 2], (1, 64)),
            "floor": np.stack((relative[:21].min(0), relative[21:].min(0))),
        },
        gain,
    )


class TestMemoRetestVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.z, cls.y, cls.rates = _fixture()

    def test_all_conditions_and_split_minima(self):
        out = v.verify(self.x, self.z, self.y)
        a = self.rates
        contrast = np.stack(
            [a[:, :, i] - a[:, :, j] for i, j in ((3, 2), (3, 1), (1, 2))], -1
        )
        np.testing.assert_array_equal(
            out["pathContrast"], np.tile(contrast, (1, 64, 1))
        )
        np.testing.assert_array_equal(out["meanContrast"], contrast.mean(axis=1))
        np.testing.assert_array_equal(out["worstAll"], self.y["floor"].min(axis=0))

    def test_hidden_side_shift_and_sign(self):
        start = np.array([[[0, 1]]], np.int8)
        seen = np.array([[[0, 1, 0, 1]]], np.int8)
        pick = np.broadcast_to(start[:, :, None, None, :], (1, 1, 4, 5, 2)).copy()
        truth = pick[..., 2, :].copy()
        truth[0, 0, 0, 1] = 0
        truth[0, 0, 1, 0] = 1
        pick[0, 0, 0, 3, 1] = 0
        pick[0, 0, 1, 3, 0] = 1
        pick[0, 0, 2, 1, 1] = 0
        np.testing.assert_array_equal(
            v.path_effects(start, seen, truth, pick), [[[0, -0.25, 0, 0.5, 0]]]
        )

    def test_reject_changed_paths_or_disclosures(self):
        for field in ("pick", "seen"):
            bad = self.z[field].copy()
            bad.flat[0] ^= 1
            with self.subTest(key=field), self.assertRaises(AssertionError):
                v.verify(self.x, {**self.z, field: bad}, self.y)
        bad = self.z["truth"].copy()
        # The first schedule in the seventh batch permits only joint changes.
        bad[42, 0, 0, 1] ^= 1
        with self.assertRaises(ValueError):
            v.verify(self.x, {**self.z, "truth": bad}, self.y)

    def test_reject_changed_gain_preserving_mean(self):
        gain = self.y["pathGain"].copy()
        gain[0, 0] += 0.125
        gain[0, 1] -= 0.125
        with self.assertRaises(AssertionError):
            v.verify(self.x, self.z, {**self.y, "pathGain": gain})
