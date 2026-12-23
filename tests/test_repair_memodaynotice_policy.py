"""Synthetic score-only tests of reversed mappings and pair contrasts."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaynotice_policy as notice


def fixture(seed=378):
    rng = np.random.default_rng(seed)
    return {
        k: rng.integers(-5, 6, size=shape).astype(np.float32)
        for k, shape in (
            ("scores", (64, 7, 4, 2, 2)),
            ("directScores", (64, 2, 4, 2, 2)),
            ("mathScores", (64, 7, 8)),
        )
    }


def margin(values):
    # Add the logit of the affirmative digit under both mappings, then
    # subtract the two negative digits. All synthetic inputs are integers.
    (yes, no), (reverse_no, reverse_yes) = values.tolist()
    return (yes + reverse_yes) - (no + reverse_no)


class NoticePolicyTest(unittest.TestCase):
    def test_lock_uses_only_diagnostic_scores(self):
        rows = {8855: fixture(), 8856: fixture(456)}
        pins = {n: str(n) for n in rows}
        with (
            patch.object(notice.data, "PINS", pins),
            patch.object(notice.data, "read", side_effect=rows.__getitem__),
        ):
            meta, out = notice.report()
        self.assertEqual(meta["run"], 8857)
        self.assertEqual(meta["sources"], ["8855", "8856"])
        self.assertEqual(
            meta["methods"],
            (
                "direct",
                "off",
                "internal",
                "explicit",
                "copyContrast",
                "explicitContrast",
                "copyBoost",
                "explicitBoost",
            ),
        )
        self.assertEqual(set(out), {"margins", "pred", "rebuild", "arithmetic"})
        self.assertEqual(out["margins"].shape, (2, 64, 8, 2, 4))
        self.assertEqual(out["margins"].dtype, np.float64)
        self.assertEqual(out["rebuild"].shape, (2, 64, 2, 4))
        self.assertEqual(out["arithmetic"].shape, (2, 64, 7))
        np.testing.assert_array_equal(
            out["pred"], (out["margins"] > 0).astype(np.int64), strict=True
        )
        for model, record in enumerate(rows.values()):
            np.testing.assert_array_equal(
                out["arithmetic"][model], record["mathScores"].argmax(-1)
            )
            for p, j in np.ndindex(64, 4):
                branches = [margin(x) for x in record["scores"][p, :, j]]
                np.testing.assert_array_equal(
                    out["rebuild"][model, p, :, j], [x > 0 for x in branches[5:]]
                )
                for bit in range(2):
                    copy, explicit = branches[1 + bit], branches[3 + bit]
                    other, named_other = branches[2 - bit], branches[4 - bit]
                    expected = [
                        margin(record["directScores"][p, bit, j]),
                        branches[0],
                        copy,
                        explicit,
                        copy - other,
                        explicit - named_other,
                        2 * copy - other,
                        2 * explicit - named_other,
                    ]
                    np.testing.assert_array_equal(
                        out["margins"][model, p, :, bit, j], expected
                    )

    def test_pure_digit_bias_cancels_and_ties_are_negative(self):
        raw = fixture()
        for values in (raw["scores"], raw["directScores"]):
            values[..., 1, :] = values[..., 0, :]
        raw["mathScores"].fill(7)
        locked = notice.policy(*raw.values())
        for value in locked.values():
            np.testing.assert_array_equal(value, 0)

    def test_precision_and_agreeing_reports(self):
        raw = fixture()
        raw["scores"][:] = [[2**25, 0], [2**25, 1]]
        raw["directScores"][:] = [[2**25, 1], [2**25, 0]]
        out = notice.policy(*raw.values())
        np.testing.assert_array_equal(out["margins"][:, 0], -1)
        np.testing.assert_array_equal(out["margins"][:, 1:4], 1)
        np.testing.assert_array_equal(out["margins"][:, 4:6], 0)
        np.testing.assert_array_equal(out["margins"][:, 6:], 1)
        np.testing.assert_array_equal(out["rebuild"], 1)

    def test_reversing_meanings_negates_every_margin(self):
        raw = fixture()
        original = notice.policy(*raw.values())
        for key in ("scores", "directScores"):
            raw[key] = raw[key][..., ::-1, :]
        reversed_mapping = notice.policy(*raw.values())
        np.testing.assert_array_equal(reversed_mapping["margins"], -original["margins"])
        np.testing.assert_array_equal(
            reversed_mapping["arithmetic"], original["arithmetic"]
        )

    def test_reject_incomplete_or_nonfinite_logits(self):
        for field in fixture():
            raw = fixture()
            raw[field] = raw[field][:-1]
            with self.assertRaises(ValueError):
                notice.policy(*raw.values())
            raw = fixture()
            raw[field].flat[-1] = np.nan
            with self.assertRaises(ValueError):
                notice.policy(*raw.values())
