"""Synthetic holdouts for transferring precomputed report thresholds."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaybulletin_policy as lock


def panel(seed=471):
    rng = np.random.default_rng(seed)
    return {
        key: rng.integers(-5, 6, size=shape).astype(np.float32)
        for key, shape in (
            ("scores", (64, 7, 4, 2, 2)),
            ("directScores", (64, 2, 4, 2, 2)),
            ("mathScores", (64, 7, 8)),
        )
    }


class BulletinPolicyTest(unittest.TestCase):
    def test_frozen_thresholds_use_receiving_domain_and_language(self):
        median = (np.arange(64).reshape(2, 2, 2, 8) - 32) / 4
        records = {8874: {"median": median.copy()}, 8875: panel(), 8876: panel(472)}
        pins = {n: str(n) for n in records}
        with (
            patch.object(lock.data, "PINS", pins),
            patch.object(lock.data, "read", side_effect=records.__getitem__),
        ):
            meta, out = lock.report()
        np.testing.assert_array_equal(records[8874]["median"], median)
        self.assertEqual(meta["run"], 8877)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(set(out), {"pred", "zero", "arithmetic", "rebuild", "margins"})
        self.assertEqual(out["pred"].shape, (2, 64, 8, 2, 4))
        self.assertEqual(out["rebuild"].shape, (2, 64, 2, 4))
        for model in range(2):
            raw = records[8875 + model]
            reference = lock.notice.policy(
                raw["scores"], raw["directScores"], raw["mathScores"]
            )
            for key, old_key in (
                ("margins", "margins"),
                ("zero", "pred"),
                ("arithmetic", "arithmetic"),
            ):
                np.testing.assert_array_equal(
                    out[key][model], reference[old_key], strict=True
                )
            for i in range(64):
                for method in range(8):
                    threshold = median[model, i // 32, i % 2, method]
                    expected = reference["margins"][i, method] > threshold
                    np.testing.assert_array_equal(
                        out["pred"][model, i, method],
                        expected.astype(np.int64),
                        strict=True,
                    )
                for branch, request in np.ndindex(2, 4):
                    (a, b), (c, d) = raw["scores"][i, 5 + branch, request].tolist()
                    expected = (a - b) - (c - d) > median[model, i // 32, i % 2, 2]
                    self.assertEqual(
                        out["rebuild"][model, i, branch, request], expected
                    )

    def test_ties_rebuild_and_zero_reference(self):
        raw = panel()
        raw["scores"][:] = [[2**25, 0], [2**25, 1]]
        raw["directScores"][:] = [[2**25, 0], [2**25, 1]]
        median = np.full((2, 2, 8), -1.0)
        median[..., 2] = 1.0
        out = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(out["zero"][:, 2], 1)
        np.testing.assert_array_equal(out["pred"][:, 2], 0)
        np.testing.assert_array_equal(out["pred"][:, 0], 1)
        np.testing.assert_array_equal(out["rebuild"], 0)
        median[..., 2] = np.nextafter(1.0, 0.0)
        lower = lock.policy(*raw.values(), median)
        np.testing.assert_array_equal(lower["pred"][:, 2], 1)
        np.testing.assert_array_equal(lower["rebuild"], 1)

    def test_no_batch_refitting(self):
        raw = panel()
        median = np.full((2, 2, 8), 0.25)
        original = lock.policy(*raw.values(), median)
        for item in raw.values():
            item[1:] *= -30
        changed = lock.policy(*raw.values(), median)
        for key in original:
            np.testing.assert_array_equal(changed[key][0], original[key][0])

    def test_invalid_thresholds(self):
        raw = panel()
        for median in (np.zeros((2, 8)), np.full((2, 2, 8), np.inf)):
            with self.assertRaises(ValueError):
                lock.policy(*raw.values(), median)
