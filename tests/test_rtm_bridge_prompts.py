import unittest

from rtm_bridge_prompts import LEVELS, TASKS, position, rows


class Chars:
    def decode(self, x, **kw):
        return "".join(x)


class Prompts(unittest.TestCase):
    def setUp(self):
        self.inputs = [
            "Ada",
            "friend",
            "Who is a friend of Ada?",
            "Where is <entity>?",
            "Where is Ada's friend?",
        ]
        self.values = ["Ben", "May"] * 2

    def test_matching(self):
        d = {r.name: r for r in rows(*self.inputs, self.values)}
        for task in TASKS:
            for mode in (*LEVELS, "restore"):
                for w in range(2):
                    v = d[f"{task}.{mode}{w}"]
                    self.assertEqual(v.text, d[task].text)
                    self.assertEqual(v.layer, LEVELS.get(mode, 7))
                    self.assertNotIn(self.values[w], v.text)
                    self.assertIn(self.values[w], d[f"{task}.context{w}"].text)
            self.assertLess(
                position(Chars(), d[task].text, "Ada", list(d[task].text)),
                len(d[task].text) - 1,
            )
        self.assertNotIn("Ada", d["direct0"].text)
        self.assertIn("Ben", d["direct0"].text)

    def test_merged(self):
        self.assertEqual(position(Chars(), "Ada? and", "Ada", ["Ad", "a?", " and"]), 1)

    def test_bad_undo(self):
        with self.assertRaises(AssertionError):
            rows(*self.inputs, self.values[:2] * 1 + ["May", "Ben"])
