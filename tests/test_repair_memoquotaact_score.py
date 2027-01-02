"""Synthetic weighted south decisions and all R8045 acceptance boundaries."""

import unittest

import numpy as np
import rtm_repair_memoquotaact_score as scoring


def synthetic():
    i = np.arange(128)
    mode = i % 4
    past = i % 8 >= 4
    reliability = i // 8 % 2
    allowed = np.zeros((128, 2, 8), bool)
    allowed[:, 0] = True
    d = {
        "site": np.where(i < 64, "north", "south"),
        "preferred": np.full(128, "amber"),
        "past": past,
        "current": mode >= 2,
        "probe": mode % 2 == 1,
        "reliability": reliability,
        "mode": mode,
        "weight": np.where(past, 1.5, 0.5) / 64,
        "allowed": allowed,
        "target": np.tile([0, 8], (128, 1)),
    }
    pred = np.tile([1, 8], (2, 64, 10, 1))
    pred[:, :, 0] = [0, 8]
    pred[1, ~past[64:], 0] = [1, 8]
    pred[:, :, 8] = pred[:, :, 0]
    pred[:, :, 2] = [0, 7]
    pred[:, reliability[64:] == 1, 4] = [0, 8]
    pred[:, past[64:], 5] = [0, 8]
    pred[:, mode[64:] == 0, 6] = [0, 8]
    table = np.tile([1, 8], (64, 5, 1))
    table[:, 0] = [0, 7]
    table[:, 1] = [0, 8]
    table[reliability[64:] == 1, 2] = [0, 8]
    table[mode[64:] == 0, 3] = [0, 8]
    table[past[64:], 4] = [0, 8]
    return d, {"pred": pred, "direct": table}


class TestQuotaScore(unittest.TestCase):
    def test_south_weighted_metrics_and_pairing(self):
        d, y = synthetic()
        # North labels are never part of the grading or diagnostic.
        d["target"][:64] = -1
        d["weight"][:64] = np.nan
        z = scoring.score(d, y)
        self.assertEqual(z["checks"].shape, (2, 64, 10, 2))
        self.assertEqual(z["checks"].dtype.kind, "b")
        self.assertEqual(z["summary"].shape, (2, 10, 2))
        np.testing.assert_array_equal(z["summary"][0, :3], [[1, 1], [0, 0], [1, 0]])
        np.testing.assert_array_equal(z["summary"][1, 0], [0.75, 0.75])
        np.testing.assert_array_equal(z["paired"][:, 5], [0.25, 0])
        np.testing.assert_array_equal(z["paired"][:, 6], [0.75, 0.5])
        np.testing.assert_array_equal(z["paired"][:, 8], [0, 0])
        np.testing.assert_array_equal(
            z["table"], [[1, 0], [1, 1], [0.5, 0.5], [0.25, 0.25], [0.75, 0.75]]
        )
        np.testing.assert_array_equal(z["vsTable"][1], [0.75, -0.25, 0.25, 0.5, 0])
        np.testing.assert_array_equal(z["ceiling"], np.ones(5))
        for key in ("pass", "both", "internal"):
            np.testing.assert_array_equal(z[key], [True, False])
        self.assertEqual(z["byReliability"].shape, (2, 2, 10, 2))
        self.assertEqual(z["byMode"].shape, (2, 4, 10, 2))
        np.testing.assert_array_equal(z["byReliability"][0, :, 4, 1], [0, 1])
        np.testing.assert_array_equal(z["byMode"][0, :, 6, 1], [1, 0, 0, 0])
        np.testing.assert_array_equal(z["tableByReliability"][:, 2, 1], [0, 1])
        np.testing.assert_array_equal(z["tableByMode"][:, 3, 1], [1, 0, 0, 0])
        np.testing.assert_array_equal(z["byMode"][1, :, 0, 1], np.full(4, 0.75))

    def test_restore_requires_both_fields_even_if_correctness_unchanged(self):
        d, y = synthetic()
        # Wrong before and after, but no restoration of the selected amount.
        y["pred"][1, 0, 8] = [1, 6]
        y["pred"][0, 0, 8] = [1, 8]
        z = scoring.score(d, y)
        self.assertEqual(z["paired"][1, 8], 0)
        self.assertFalse(z["restored"].any())
        for key in ("pass", "both", "internal"):
            self.assertFalse(z[key].any())

    def test_all_preregistered_boundaries(self):
        acc = np.full(2, 0.8)
        gaps = np.tile([0, 0.1, 0.1, 0.02, 0.02, 0.05, 0.05, -1, 0, 0.02], (2, 1))
        direct = np.full((2, 5), 0.02)
        restored = np.ones(2, dtype=bool)

        def gates():
            record = scoring._gates(acc, gaps, direct, restored)
            self.assertTrue(all(v[1] for v in record.values()))
            return tuple(v[0] for v in record.values())

        self.assertEqual(gates(), (True, True, True))
        for array, key, stage in (
            (acc, 0, 0),
            (gaps, (0, 1), 0),
            (gaps, (0, 2), 0),
            (gaps, (0, 5), 0),
            (gaps, (0, 6), 0),
            (gaps, (0, 3), 1),
            (gaps, (0, 4), 1),
            (gaps, (0, 9), 2),
            (direct, (0, 0), 2),
        ):
            with self.subTest(key=key, stage=stage):
                saved = array[key]
                array[key] -= 1e-6
                self.assertEqual(gates(), tuple(s < stage for s in range(3)))
                array[key] = saved

    def test_invalid_actions_weights_and_layout(self):
        d, y = synthetic()
        for field in ("pred", "direct"):
            for bad in ([2, 8], [0, 9], [0, 0]):
                changed = y[field].copy()
                changed.reshape(-1, 2)[0] = bad
                with self.assertRaises(ValueError):
                    scoring.score(d, {**y, field: changed})
            with self.assertRaises(ValueError):
                scoring.score(d, {**y, field: y[field][:-1]})
        for value in (-1, np.nan, 1):
            d["weight"][-1] = value
            with self.assertRaises(ValueError):
                scoring.score(d, y)


if __name__ == "__main__":
    unittest.main()
