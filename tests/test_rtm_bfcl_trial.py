import json
import unittest

from rtm_bfcl_trial import RUNS, make
from test_rtm_bfcl_questions import dummy


class BlindTest(unittest.TestCase):
    def test_views(self):
        rows = [dummy(2), dummy(3), dummy(4)]
        for name, n in zip(RUNS, [5, 2, 3, 2], strict=True):
            entries, texts = make(rows, [0, 1, 1], name)
            self.assertEqual(len(entries), 3 * n)
            self.assertEqual(len(texts), 3 * n)
            self.assertNotIn("Monthly", json.dumps(entries))
            self.assertEqual("scores" in entries[0], name == "lexical")
            if name.endswith("pair"):
                for i in range(0, len(entries), 2):
                    a, b = entries[i : i + 2]
                    self.assertEqual(a["order"][1:] + a["order"][:1], b["order"])
                    self.assertNotEqual(texts[i], texts[i + 1])
        with self.assertRaises(ValueError):
            make([], [], "unknown")
