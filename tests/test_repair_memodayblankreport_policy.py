"""Synthetic offsets with shuffled displays and independent tool instructions."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayblankreport_policy as lock


def fixture():
    rng = np.random.default_rng(149)
    display = np.stack([rng.permutation([0, 0, 1, 1]) for _ in range(64)])
    scores = rng.integers(-6, 7, size=(2, 6, 64, 2, 2, 2)).astype(np.float32)
    scores[:, 0, :, 1] = scores[:, 0, :, 0]
    margins = rng.integers(-6, 7, size=(2, 64, 8, 2, 4)).astype(np.float64)
    return scores, display, margins


class BlankReportTest(unittest.TestCase):
    def test_original_margins_and_display_indices_only(self):
        scores, display, original = fixture()
        pins = {n: str(n) for n in (8877, 8887, 8889, 8890)}
        records = {
            8887: {"display": display},
            8889: {"scores": scores[0]},
            8890: {"scores": scores[1]},
        }
        with (
            patch.object(lock.data, "PINS", pins),
            patch.object(lock.data, "read", side_effect=records.__getitem__),
            patch.object(
                lock.bulletin, "read", return_value={"margins": original}
            ) as read,
        ):
            meta, out = lock.report()
        read.assert_called_once_with(8877)
        self.assertEqual(meta["run"], 8891)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(set(out), {"pred", "margins", "offset"})
        offset = np.empty((2, 64, 4, 2, 4), dtype=np.float64)
        for model, p, method, bit, j in np.ndindex(offset.shape):
            k = (0, 1, 2 + bit, 4 + bit)[method]
            d = display[p, j]
            (a, b), (c, e) = scores[model, k, p, d].tolist()
            offset[model, p, method, bit, j] = (a - b) - (c - e)
        expected = original[:, :, :4] - offset
        np.testing.assert_array_equal(out["offset"], offset, strict=True)
        np.testing.assert_array_equal(out["margins"], expected, strict=True)
        np.testing.assert_array_equal(
            out["pred"], (expected > 0).astype(np.int64), strict=True
        )

    def test_float64_and_strict_tie(self):
        scores, display, original = fixture()
        scores.fill(0)
        scores[..., 0, 0] = scores[..., 1, 0] = 2**25
        scores[..., 1, 1] = 1
        original.fill(1)
        original[0, 0, 1, 0, 2] = np.nextafter(1.0, 2.0)
        out = lock.policy(scores[0], display, original[0, :, :4])
        np.testing.assert_array_equal(out["offset"], 1.0)
        self.assertEqual(out["pred"].sum(), 1)
        self.assertEqual(out["pred"][0, 1, 0, 2], 1)

    def test_report_permutation_preserves_alignment(self):
        scores, display, original = fixture()
        order = [2, 0, 3, 1]
        margins = original[0, :, :4]
        before = lock.policy(scores[0], display, margins)
        after = lock.policy(scores[0], display[:, order], margins[..., order])
        for key in before:
            np.testing.assert_array_equal(before[key][..., order], after[key])

    def test_reject_changed_direct_or_malformed_inputs(self):
        scores, display, original = fixture()
        margins = original[0, :, :4]
        scores[0, 0, 0, 1, 0, 0] += 1
        with self.assertRaises(ValueError):
            lock.policy(scores[0], display, margins)
        with self.assertRaises(ValueError):
            lock.policy(scores[1], display, original[0])
        display[0, 0] = 2
        with self.assertRaises(ValueError):
            lock.policy(scores[1], display, margins)
