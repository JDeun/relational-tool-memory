"""Fresh toy streams only. No downloaded data or other experimental fixtures."""

import unittest
from fractions import Fraction as F
from unittest.mock import Mock

from rtm_stream_trust497 import _binary, replay, run


def _small_reference(y, delay, share):
    # Enumerate each context's past labels afresh, with exact rational weights.
    # For streams shorter than 384 each window expert duplicates an expanding one.
    assert len(y) < 384
    probs = []
    weights = [F(1, 3)] * 3
    out = []
    for t in range(len(y)):
        i = t - delay
        if i >= 0:
            masses = [
                w * (p if y[i] else 1 - p)
                for w, p in zip(weights, probs[i], strict=True)
            ]
            weights = [(1 - share) * m / sum(masses) + share / 3 for m in masses]
        current = []
        for k in (0, 1, 4):
            ids = [
                j
                for j in range(0 if k == 0 else delay + k - 1, i + 1)
                if y[j - delay + 1 - k : j - delay + 1] == y[i + 1 - k : i + 1]
            ]
            current.append(F(1 + 2 * sum(y[j] for j in ids), 2 + 2 * len(ids)))
        probs.append(current)
        p = sum(w * v for w, v in zip(weights, current, strict=True))
        out.append(round(1_000_000 * p))
    return out


class TestDelayedTrust(unittest.TestCase):
    def test_empty_and_priors(self):
        self.assertEqual(
            set(replay([], 1)),
            {"last", "global", "long", "short", "mix", "static", "adaptive"},
        )
        for delay in (1, 8):
            forecasts = replay([1] * (delay + 1), delay)
            for values in forecasts.values():
                self.assertEqual(values[:delay], [500_000] * delay)
            self.assertEqual(forecasts["last"][-1], 990_000)
            self.assertEqual(forecasts["global"][-1], 750_000)
            for name in ("long", "short"):
                self.assertEqual(forecasts[name][-1], 500_000)
            for name in ("mix", "static", "adaptive"):
                self.assertEqual(forecasts[name][-1], 583_333)
        with self.assertRaises(ValueError):
            replay([1], 0)

    def test_delay_and_incomplete_prefixes(self):
        pred = replay([1] + [0] * 8, 2)
        self.assertEqual(pred["last"][:4], [500_000, 500_000, 990_000, 10_000])
        self.assertEqual(pred["global"][:4], [500_000, 500_000, 750_000, 500_000])
        for key in ("long", "short"):
            self.assertEqual(pred[key], [500_000] * 8 + [250_000])

    def test_unrevealed_suffix_cannot_change_predictions(self):
        prefix = [1, 0, 0, 1, 1] * 85
        for delay in (1, 8):
            a = replay(prefix + [0] * 20, delay)
            b = replay(prefix + [1] * 20, delay)
            first = len(prefix) + delay
            for key in a:
                self.assertEqual(a[key][:first], b[key][:first])
            self.assertNotEqual(a["last"][first], b["last"][first])

    def test_sliding_eviction_is_by_reveal_time(self):
        pred = replay([0] * 5 + [1] + [0] * 390, 1)
        # The single positive target follows 0000. The following four targets
        # have different contexts but they still occupy four window positions.
        self.assertEqual(pred["short"][389], round(1_500_000 / 381))
        self.assertEqual(pred["short"][390], round(500_000 / 381))
        self.assertEqual(pred["long"][390], round(1_500_000 / 383))

    def test_delayed_scores_use_saved_forecasts(self):
        y = [1, 0, 0, 0, 1, 1, 0, 1, 0] * 4
        for delay in (1, 8):
            pred = replay(y, delay)
            self.assertEqual(pred["static"], _small_reference(y, delay, F(0)))
            self.assertEqual(pred["adaptive"], _small_reference(y, delay, F(1, 384)))
            self.assertNotEqual(pred["adaptive"], pred["static"])

    def test_label_encoding_and_digest_guard(self):
        for value in ("1", "1.0", "TRUE", "Up"):
            self.assertEqual(_binary(value), 1)
        for value in ("0", "0.0", "False", "DOWN"):
            self.assertEqual(_binary(value), 0)
        for value in ("", "other", None):
            with self.assertRaises(ValueError):
                _binary(value)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            run(Mock(read_bytes=Mock(return_value=b"toy")), "0" * 64)
