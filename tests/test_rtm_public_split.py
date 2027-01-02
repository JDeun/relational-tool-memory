import itertools
import unittest

from rtm_public_split import expected, inventory, scan


class PublicSplitTest(unittest.TestCase):
    def test_exact(self):
        rows = list(itertools.combinations(range(6), 3))
        for k in range(6):
            hit = sum(0 in r and not set(range(1, k + 1)) <= set(r) for r in rows)
            self.assertAlmostEqual(hit / len(rows), expected(6, k, 3))

    def test_graph(self):
        def row(i, n, d):
            def tool(name, desc):
                return {"name": name, "description": desc, "parameters": {}}

            return {
                "question": str(i),
                "function": [tool(n, d), tool("unique" + str(i), str(i))],
            }

        s = inventory(
            [
                row(1, "foo", "one"),
                row(2, "Foo", "other"),
                row(3, "bar", " Other "),
                row(4, "x", "four"),
            ]
        )
        self.assertEqual((s["name_shared"], s["by_name"], s["combined"]), (2, 3, 2))
        self.assertEqual(s["rows_largest"], [1, 2, 3])
        self.assertFalse(any(s["crossing"].values()))

    def test_bad_blob(self):
        with self.assertRaises(ValueError):
            scan(b"{}")
