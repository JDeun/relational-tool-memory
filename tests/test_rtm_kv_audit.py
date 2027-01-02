import unittest

from rtm_kv_audit import PATHS, audit
from rtm_kv_tools import cases


def _perfect(n):
    return {"related": n, "other": n, "both": n, "match": n}


def _fixture():
    worlds = [cases(0), cases(1)]
    summary = {}
    raw = []
    for tag in ("06", "17"):
        rows = []
        summary[tag] = []
        for r, group in enumerate(worlds):
            scores = {
                name: {"all": _perfect(16), "edits": _perfect(8)} for name in PATHS
            }
            summary[tag].append({"repeat": r, "scores": scores})
            for i, case in enumerate(group):
                pred = {name: case["target"].copy() for name in PATHS}
                rows.append(
                    {
                        "repeat": r,
                        "index": i,
                        "edit": case["error"],
                        "predictions": pred,
                    }
                )
        raw.append({"tag": tag, "rows": rows})
    return *raw, summary


class TestAudit(unittest.TestCase):
    def test_disagreement_is_measured(self):
        a, b, s = _fixture()
        i = next(
            i for i, c in enumerate(cases(0)) if c["error"] and c["order"] == [1, 0]
        )
        a["rows"][i]["predictions"]["prefix"][1] ^= 1
        counts = s["06"][0]["scores"]["prefix"]
        for subset in ("all", "edits"):
            for key in ("related", "both", "match"):
                counts[subset][key] -= 1
        result = audit(a, b, s)
        self.assertEqual(result["06"]["prefix_disagreements"], [1, 0])
        self.assertFalse(result["06"]["prefix_match"])
        self.assertTrue(result["17"]["prefix_match"])
        counts["edits"]["related"] += 1
        with self.assertRaises(ValueError):
            audit(a, b, s)

    def test_full_match_is_not_correctness(self):
        a, b, s = _fixture()
        i = next(i for i, c in enumerate(cases(0)) if not c["error"])
        pred = a["rows"][i]["predictions"]
        for name in PATHS:
            counts = s["06"][0]["scores"][name]["all"]
            if name == "direct":
                counts["match"] -= 1
            else:
                pred[name] = [1 - v for v in pred[name]]
                for key in ("related", "other", "both"):
                    counts[key] -= 1
        self.assertTrue(audit(a, b, s)["06"]["prefix_match"])
        pred["linked"][0] ^= 1
        with self.assertRaises(ValueError):
            audit(a, b, s)

    def test_malformed_ledger(self):
        a, b, s = _fixture()
        row = a["rows"][0]
        pred = row["predictions"]
        for data, k, bad in (
            (a, "tag", "17"),
            (a, "rows", a["rows"][:-1]),
            (row, "index", True),
            (row, "repeat", 1),
            (row, "edit", 1 - row["edit"]),
            (pred, "direct", [1 - v for v in pred["direct"]]),
            (pred, "removed", [0, 2]),
            (pred, "reverse", [0, False]),
            (pred, "delta", [0]),
            (row, "predictions", {"full": [0, 0]}),
        ):
            with self.subTest(key=k):
                original = data[k]
                data[k] = bad
                with self.assertRaises(ValueError):
                    audit(a, b, s)
                data[k] = original
