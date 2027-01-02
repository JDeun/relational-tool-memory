"""Synthetic fixed-path comparisons with contexts spread over different batches."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_fixedcompare import combine, panel


def sample(step=13, offset=3):
    layout = (np.arange(32, dtype=np.int64).reshape(8, 4) * step + offset) % 32
    context = layout // 4
    english = layout % 2 == 0
    conflict = (layout // 2 % 2) == (context % 2)
    a = context % 3 == 0
    yes = np.stack((a, a ^ conflict), -1)
    # First reference gets every A correct, second every Korean row, third none.
    good = np.zeros((4, 8, 4, 2), bool)
    good[0, ..., 0] = True
    good[1] = ~english[..., None]
    good[3] = (
        ((context < 4) & (conflict | english))
        | (((context == 4) | (context == 5)) & conflict & english)
        | ((context == 6) & ~english)
    )[..., None]
    good[3, ..., 0] |= (context == 7) & ~conflict & english
    unit = 2**20
    peak = np.repeat(np.arange(100, 104, dtype=np.int64)[:, None], 8, axis=1) * unit
    baseline = np.full((4, 8), 95 * unit, np.int64)
    # Peak and maximum extra memory occur in different batches for arm zero.
    peak[0, 1], baseline[0, 1] = 110 * unit, 109 * unit
    raw = {
        "scores": (good == yes).astype(np.float32),
        "ns": np.outer(np.arange(1, 5, dtype=np.int64), [5, 2, 8, 6, 1, 4, 3, 7])
        * 10**9,
        "peak": peak,
        "baseline": baseline,
    }
    return raw, yes, conflict, english, layout


class FixedComparison(unittest.TestCase):
    def test_shuffled_contexts_and_corrections(self):
        expected = {
            "hits": [32, 32, 0, 33],
            "byType": [[16, 16], [16, 16], [0, 0], [22, 11]],
            "language": [[16, 16], [0, 32], [0, 0], [21, 12]],
            "contexts": [[4] * 8, [4] * 8, [0] * 8, [6, 6, 6, 6, 2, 2, 4, 1]],
            "fixed": [16, 21, 33],
            "lost": [15, 20, 0],
        }
        for step, offset in ((13, 3), (1, 0), (27, 12)):
            result = panel(*sample(step, offset))
            json.dumps(result, allow_nan=False)
            for key, value in expected.items():
                with self.subTest(step=step, key=key):
                    self.assertEqual(result[key], value)

    def test_costs_and_zero_hits(self):
        result = panel(*sample())
        self.assertEqual(result["seconds"], [36, 72, 108, 144])
        self.assertEqual(result["medianSeconds"], [4.5, 9, 13.5, 18])
        np.testing.assert_allclose(
            result["p95Seconds"], [7.65, 15.3, 22.95, 30.6], atol=1e-12, rtol=0
        )
        self.assertEqual(result["perCorrect"], [36 / 32, 72 / 32, None, 144 / 33])
        self.assertEqual(result["peakMiB"], [110, 101, 102, 103])
        self.assertEqual(result["extraMiB"], [5, 6, 7, 8])

    def test_cluster_counts_per_panel(self):
        panels = [panel(*sample(step, 5)) for step in (3, 7, 11)]
        for n in (1, 2, 3):
            result = combine(panels[:n])
            json.dumps(result, allow_nan=False)
            for key in ("hits", "byType", "language", "fixed", "lost"):
                self.assertEqual(result[key], (np.array(panels[0][key]) * n).tolist())
            first, second, third = result["comparisons"]
            self.assertEqual(first, second)
            # Candidate-minus-reference per situation: +2 four times,
            # -2 twice, one tie and -3. The other panel identities stay separate.
            self.assertEqual(first["net"], n)
            self.assertEqual(first["wins"], 4 * n)
            self.assertEqual(first["ties"], n)
            self.assertEqual(first["losses"], 3 * n)
            self.assertEqual(first["leaveOne"], [n - 2, n + 3])
            self.assertEqual(first["denominator"], 1 << (8 * n))
            self.assertEqual(third["net"], 33 * n)
            self.assertEqual(third["wins"], 8 * n)
            self.assertEqual(third["leaveOne"], [33 * n - 6, 33 * n - 1])
            # Only the two unanimous signs reach the observed total.
            self.assertEqual(third["numerator"], 2)
            self.assertEqual(third["denominator"], 1 << (8 * n))

    def test_last_path_is_candidate_even_with_two_paths(self):
        raw, *labels = sample()
        pair = panel({key: a[[3, 2]] for key, a in raw.items()}, *labels)
        self.assertEqual(pair["hits"], [33, 0])
        self.assertEqual(pair["fixed"], [0])
        self.assertEqual(pair["lost"], [33])
        self.assertIsNone(pair["perCorrect"][1])
        self.assertEqual(combine([pair])["comparisons"][0]["net"], -33)
        complete = panel(raw, *labels)
        for panels in ([], [pair] * 4, [pair, complete]):
            with self.assertRaises(ValueError):
                combine(panels)

    def test_reject_inconsistent_pairing(self):
        raw, yes, conflict, english, layout = sample()
        for bad in (
            (yes, conflict, english, layout * 0),
            (yes, conflict, english, layout + 1),
            (yes, conflict, english, layout.astype(float)),
            (yes, ~conflict, english, layout),
            (yes, conflict, ~english, layout),
            (yes ^ english[..., None], conflict, english, layout),
            (np.zeros_like(yes), np.zeros_like(conflict), english, layout),
        ):
            with self.assertRaises((ValueError, AssertionError)):
                panel(raw, *bad)

    def test_reject_invalid_measurements(self):
        raw, *labels = sample()
        for key, value in (
            ("scores", np.nan),
            ("ns", 0),
            ("peak", 1),
            ("baseline", -1),
        ):
            bad = raw[key].copy()
            bad.flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel({**raw, key: bad}, *labels)
        for key in raw:
            with self.subTest(key=key), self.assertRaises(ValueError):
                panel({**raw, key: raw[key].astype(float)}, *labels)
        with self.assertRaises(ValueError):
            panel({key: a[:1] for key, a in raw.items()}, *labels)
