"""Synthetic score and timing checks for the serial and co-arriving readers."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayserve_policy as policy


def fixture():
    rng = np.random.default_rng(172)
    panel = (2, 6, 64)
    scores = rng.integers(-2, 3, size=(*panel, 4, 2, 8)).astype(np.float32)
    scores[:, 0] = 0
    scores[:, 1:4, :, :, 1] = 0
    future = np.stack([rng.permutation(8) for _ in range(64)]).reshape(64, 4, 2)
    choice = rng.integers(2, size=64)
    pred = np.empty((*panel, 4), dtype=np.int64)
    # Separate scalar reference for all six methods and both arrival modes.
    for mode, method, i, j in np.ndindex(pred.shape):
        pair = future[i, j]
        bit = choice[i]
        if method == 0:
            result = pair[bit]
        else:
            x = scores[mode, method, i, j].astype(float)
            values = x[0] if method < 4 else x[bit] - x[1 - bit]
            result = max(sorted(pair), key=values.__getitem__)
        pred[mode, method, i, j] = result
    factors = np.tile(np.array([0, 1, 1, 1, 2, 2])[None, :, None], (2, 1, 64))
    done = np.ones((*panel, 4))
    done[0] *= np.arange(1, 5) / 4
    energy = np.empty((2, 6, 8, 2), dtype=np.int64)
    energy[:] = [90, 104]
    energy[:, 0] = -1
    energy[0, 1, 0] = -1
    energy[1, 2, 3] = 0
    raw = {
        "pred": pred,
        "scores": scores,
        "cacheBytes": factors * 1711,
        "tokens": factors * (np.arange(64) + 31),
        "peakExtra": factors * 100,
        "storageBytes": factors * 2021,
        "baseBytes": factors * 300,
        "reserved": factors * 600,
        "forwards": (factors > 0) * np.array([5, 2])[:, None, None],
        "completedMs": done,
        "wallMs": done[..., -1].copy(),
        "cpuMs": np.ones(panel),
        "mJ": energy,
    }
    return raw, future, choice


class ServePolicyTest(unittest.TestCase):
    def test_independent_decisions_and_unavailable_energy(self):
        raw, future, choice = fixture()
        result = policy.validate(raw, future, choice)
        np.testing.assert_array_equal(result["pred"], raw["pred"], strict=True)
        np.testing.assert_array_equal(
            result["matches"], (raw["pred"][0] == raw["pred"][1]).sum((1, 2))
        )
        self.assertEqual(result["energyAvailable"].sum(), 2 * 5 * 8 - 2)
        reversed_pred = policy.decode(raw["scores"], future[..., ::-1], choice)
        np.testing.assert_array_equal(result["pred"][:, 1:], reversed_pred[:, 1:])
        self.assertTrue(np.all(result["pred"][:, 0] != reversed_pred[:, 0]))

    def test_float64_differences_and_ties(self):
        raw, future, choice = fixture()
        future[:] = [6, 2]
        choice[::2], choice[1::2] = 0, 1
        x = raw["scores"]
        x.fill(0)
        x[:, 4:, :, :, 0, [2, 6]] = 2**25
        x[:, 4:, :, :, 1, 2] = 1
        y = policy.decode(x, future, choice)
        self.assertTrue((y[:, 1:4] == 2).all())
        self.assertTrue((y[:, 4:, ::2] == 6).all())
        self.assertTrue((y[:, 4:, 1::2] == 2).all())

    def test_two_model_shape_without_outcome_access(self):
        raw, future, choice = fixture()
        order = np.tile(np.arange(12), (8, 1))
        raw.update(order=order, directRepeats=np.asarray(512))
        archive = {
            8763: {"future": future, "choice": choice},
            8764: {"choice": choice, "order": order},
            8765: raw,
            8766: raw,
        }
        with (
            patch.object(policy.data, "PINS", {k: str(k) for k in archive}),
            patch.object(policy.data, "read", side_effect=archive.__getitem__),
        ):
            meta, lock = policy.report()
        self.assertEqual(meta["run"], 8767)
        self.assertEqual(lock["pred"].shape, (2, 2, 6, 64, 4))
        self.assertEqual(lock["matches"].shape, (2, 6))

    def test_one_field_tampering(self):
        raw, future, choice = fixture()
        for key, pos in (
            ("pred", (1, 5, 63, 3)),
            ("scores", (0, 3, 0, 0, 1, 0)),
            ("scores", (1, 0, 1, 2, 0, 3)),
            ("cacheBytes", (1, 5, 0)),
            ("tokens", (0, 1, 3)),
            ("forwards", (1, 2, 5)),
            ("peakExtra", (0, 0, 5)),
            ("mJ", (1, 0, 7, 0)),
            ("completedMs", (1, 2, 6, 2)),
            ("completedMs", (0, 4, 6, 0)),
            ("wallMs", (0, 3, 1)),
        ):
            with self.subTest(key=key, pos=pos):
                bad = raw[key].copy()
                bad[pos] += 1
                with self.assertRaises((ValueError, AssertionError)):
                    policy.validate({**raw, key: bad}, future, choice)
