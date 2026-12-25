"""Tiny hand-computed fixtures only, without running the registered panel."""

import unittest

import rtm_repair_memodaydory_mirror_audit as check


class MirrorAuditTests(unittest.TestCase):
    def test_mirrored_effect_and_setting_pair(self):
        self.assertEqual(
            check._expected(0, 0, 2, False), ("00000101" + "0" + "01" + "01", "0")
        )
        self.assertEqual(
            check._expected(85, 1, 2, False), ("11001001" + "1" + "11" + "01", "0")
        )
        self.assertEqual(
            check._expected(0, 2, 5, False), ("00000101" + "0" + "01" + "00", "0")
        )
        self.assertEqual(
            check._expected(0, 0, 2, True), ("00000101" + "0" + "00" + "00", "0")
        )

    def test_identical_observations_opposite_answers(self):
        # Only the unobserved target effect changes.
        left = check._expected(0, 0, 3, True)
        right = check._expected(0, 2, 3, True)
        self.assertEqual(left[0], right[0])
        self.assertNotEqual(left[1], right[1])
        self.assertEqual(check._forecast(left[0]), check._forecast(right[0]))

    def test_signed_revision(self):
        row = check._forecast("00000101" + "0" + "01" + "01")
        self.assertEqual(row["same"], "?01?0")
        self.assertEqual(row["active"], row["same"])
        self.assertEqual(
            check._forecast("00000101" + "1" + "01" + "01")["active"], "?10?1"
        )
        for key in ("other", "onlyOne", "noAnchor", "unstructured"):
            self.assertEqual(row[key], "?????")

    def test_hidden_coordinates(self):
        # Distinct sentinels detect a cross-branch or withheld-bit leak.
        views = check._views(4, "abcdefghijklm")
        self.assertEqual(
            views,
            {
                "before": (4, "abcdefghi"),
                "same": (4, "abcdefghijk"),
                "other": (4, "abcdefghilm"),
                "noAnchor": (4, "abcdefghjk"),
                "onlyOne": (4, "bdfhik"),
            },
        )

    def test_ceiling(self):
        self.assertEqual(check._ceiling({"A": [2, 0], "B": [0, 2]}, 4, True), 4)
        self.assertEqual(check._ceiling({"A": [1, 1], "B": [1, 1]}, 4, False), 2)
        for groups, n, info in (
            ({"A": [1, 1]}, 2, True),
            ({"A": [1, 0]}, 1, False),
            ({"A": [0, 1], "B": [0, 3]}, 4, True),
            ({}, 0, False),
        ):
            with self.assertRaises(ValueError):
                check._ceiling(groups, n, info)

    def test_schema_guards(self):
        doc = {
            "calls": ["0000010100101"],
            "plans": ["0"],
            "bits": {k: [v] for k, v in check._forecast("0000010100101").items()},
        }
        check._columns(doc, ["0"], 1)
        with self.assertRaises(ValueError):
            check.audit(doc, ["0"], False)
        with self.assertRaises(ValueError):
            check.audit(doc, ["0"], 0)
        with self.assertRaises(ValueError):
            check._columns(doc, [True], 1)
        with self.assertRaises(ValueError):
            check._columns({**doc, "world": 0}, ["0"], 1)
        del doc["bits"]["onlyOne"]
        with self.assertRaises(ValueError):
            check._columns(doc, ["0"], 1)
