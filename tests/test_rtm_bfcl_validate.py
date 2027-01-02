import copy
import hashlib
import json
import unittest

from rtm_bfcl_trial import make
from rtm_bfcl_validate import gold, verify_record
from test_rtm_bfcl_questions import dummy


class VerifyTest(unittest.TestCase):
    def test_id(self):
        rows = [{**dummy(3), "id": i} for i in [3, 7]]
        g = [
            {"id": 7, "ground_truth": [{"getYear": {}}]},
            {"id": 3, "ground_truth": [{"print_week": {}}]},
        ]

        def decode(a):
            return gold(rows, "\n".join(json.dumps(v) for v in a).encode())

        self.assertEqual(decode(g), [2, 1])
        for bad in [g[:1], g + g, [g[1], {"id": 7, "ground_truth": [{"other": {}}]}]]:
            with self.assertRaises(ValueError):
                decode(bad)

    def test_corrupt(self):
        rows = [dummy(2), dummy(4)]
        entries, texts = make(rows, [0, 1], "lexical")
        record = {
            "run": "lexical",
            "question_sha256": "f",
            "revision": "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8",
            "entries": entries,
            "prompt_sha256": hashlib.sha256(
                json.dumps(texts, ensure_ascii=False).encode()
            ).hexdigest(),
        }

        def read(r):
            return verify_record("lexical", r, rows, [0, 1], "f")

        self.assertEqual(len(read(record)), 2)
        for field in ("scores", "order", "view"):
            r = copy.deepcopy(record)
            if field == "scores":
                r["entries"][1]["scores"]["bm25"][0] += 0.5
            elif field == "order":
                r["entries"][2]["order"].reverse()
            else:
                r["entries"][0]["view"] = "none"
            with self.assertRaises(AssertionError):
                read(r)
