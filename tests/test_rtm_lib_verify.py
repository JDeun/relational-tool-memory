import base64
import struct
import unittest

from rtm_lib_verify import _ranks, _unique, check


def packed(*values):
    return base64.b64encode(struct.pack(f"<{len(values)}H", *values)).decode()


def record():
    def event(t, n, pos, scores):
        return {
            "t": t,
            "n": n,
            "pos": pos,
            "ranks": {"bank": packed(*([0] * len(scores))), "other": packed(*scores)},
        }

    return {
        "ticks": 4,
        "events": [
            event(0, 3, [0, 1], [0, 1, 1]),
            event(2, 1, [], [0]),
            event(3, 1, [0], [0]),
        ],
        "alarm": {"bank": "1010", "other": "0101"},
        "alerts": {"bank": 2, "other": 2},
        "false": {"bank": 0, "other": 1},
    }


class VerifyArchive(unittest.TestCase):
    def setUp(self):
        self.groups = {
            "trainA": {"learn": [frozenset("abcd")]},
            "testA": {
                str(i): [frozenset(r) for r in ("a", "bcq", "a", "x", "d")]
                for i in range(24)
            },
        }
        self.raw = {
            "cohort": "A",
            "methods": ["bank", "other"],
            "projects": [record() for _ in range(24)],
        }

    def test_mixed_unseen_returned(self):
        v = check(self.groups, "A", self.raw)
        self.assertEqual(v["events"], 72)
        self.assertEqual(
            (v["known"], v["oov"], v["mixed"], v["oov_only"]), (72, 48, 24, 24)
        )
        self.assertEqual(v["alarm_bits"], 192)

    def test_future_or_missing_candidate(self):
        self.raw["projects"][0]["events"][0]["ranks"]["bank"] = packed(0, 0)
        with self.assertRaises(ValueError):
            check(self.groups, "A", self.raw)

    def test_labels(self):
        for key, value in (("pos", [1, 0]), ("pos", [False, 1]), ("t", 1), ("n", 2)):
            row = record()
            row["events"][0][key] = value
            self.raw["projects"][0] = row
            with self.assertRaises(ValueError):
                check(self.groups, "A", self.raw)

    def test_false_alarm_on_pure_oov(self):
        self.raw["projects"][0]["false"]["bank"] = 1
        with self.assertRaises(ValueError):
            check(self.groups, "A", self.raw)

    def test_rank_encoding(self):
        _ranks("", 0, True)
        _ranks(packed(0, 1, 0), 3, False)
        for data, bank in (
            (packed(1, 0), True),
            (packed(0, 2), False),
            (packed(1, 256), False),
            ("!!!!!!!!", False),
        ):
            with self.assertRaises(ValueError):
                _ranks(data, 2, bank)

    def test_duplicate_and_identity(self):
        with self.assertRaises(ValueError):
            _unique([("a", 1), ("a", 2)])
        self.raw["extra"] = "00000000-0000-0000-0000-000000000000"
        with self.assertRaises(ValueError):
            check(self.groups, "A", self.raw)
