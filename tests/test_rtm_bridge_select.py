import itertools
import json
import unittest

from rtm_bridge_select import FILE, aliases, visible


class Selection(unittest.TestCase):
    def test_manifest(self):
        d = json.loads(FILE.read_bytes())
        self.assertEqual(len(d["pages"]), 30)
        self.assertEqual(sum(d["excluded"].values()) + len(d["cases"]), 3000)
        self.assertEqual(len(d["cases"]), 23)
        for key in ("subject", "natural", "id"):
            self.assertEqual(len({c[key] for c in d["cases"]}), 23)

    def test_candidates(self):
        for c in json.loads(FILE.read_bytes())["cases"]:
            for pair in c["heads"]:
                self.assertEqual(len(set(pair)), 2)
            for key in ("natural", "first", "outer"):
                text = c[key].replace(
                    "<entity>", "the " + c["relation"] + " of " + c["subject"]
                )
                self.assertTrue(
                    visible(text, c["subject"], list(itertools.chain(*c["names"])))
                )

    def test_alias(self):
        self.assertEqual(
            aliases({"answer": "  Alpha", "answer_alias": [" ALPHA", "Beta", ""]}),
            {"alpha", "beta"},
        )

    def test_substring(self):
        self.assertFalse(visible("How about Birch?", "Birch", ["BIR"]))
        self.assertFalse(visible("X and X", "X", []))
        self.assertTrue(visible("X and Y", "X", ["Z"]))
