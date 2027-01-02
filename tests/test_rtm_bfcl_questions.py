import unittest

from rtm_bfcl_questions import (
    FIELDS,
    PAIR,
    competition,
    inputs,
    lexical,
    order,
    parse,
    prompt,
)


def dummy(n=4):
    return {
        "question": [[{"role": "user", "content": "Read monthly data"}]],
        "function": [
            {
                "name": name,
                "description": "operation " + str(k),
                "parameters": {
                    "required": ["abc"],
                    "properties": {"abc": {}, "date": {}},
                },
            }
            for k, name in enumerate(
                ["readMonthly", "getYear", "print_week", "getCost"][:n]
            )
        ],
    }


class QuestionsTest(unittest.TestCase):
    def test_rotation(self):
        for n in (2, 3, 4):
            x, y = [order(3, n, k) for k in PAIR]
            self.assertEqual(x[1:] + x[:1], y)
            self.assertEqual(sorted(x), list(range(n)))
            self.assertTrue(all(i != j for i, j in zip(x, y, strict=True)))
            a, b = [lexical(dummy(n), 3, k)["scores"] for k in PAIR]
            for k, v in a.items():
                self.assertEqual(v[1:] + v[:1], b[k])

    def test_visibility(self):
        row = dummy()
        s = [prompt(row, 1, v) for v in FIELDS]
        self.assertNotIn("operation", s[0])
        self.assertNotIn("getYear", s[1])
        self.assertIn("abc*", s[1])
        self.assertNotIn("date", s[2])
        self.assertIn("operation", s[2])
        self.assertEqual(
            len({tuple(inputs(row, 9, v)[1]) for v in FIELDS + ("full",)}), 1
        )
        with self.assertRaises(ValueError):
            order(3, 2, "wrong")

    def test_midrank(self):
        self.assertEqual(competition([7, 7, 3]), [-1.0, -1.0, -2.5])
        with self.assertRaises(ValueError):
            parse(b"{}")
