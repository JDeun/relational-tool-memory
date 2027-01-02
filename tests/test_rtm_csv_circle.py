import unittest

from rtm_csv_circle import INPUTS, RULES, World, extract, history


class CsvCircleTest(unittest.TestCase):
    def test_lexicographic_domain(self):
        self.assertEqual(len(RULES), 96)
        self.assertEqual(RULES[0], (0, 1, 2, 0, 0))
        self.assertEqual(RULES[4], (0, 1, 3, 0, 0))
        self.assertEqual(RULES[-1], (3, 2, 1, 1, 1))
        self.assertEqual(len(INPUTS), 16)
        self.assertEqual(INPUTS[6], (0, 1, 1, 0))

    def test_history_alignment(self):
        rows = history((2, 3, 1, 1, 0))
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[0], (0, 0, 0, 0, 0, 1))
        self.assertEqual(rows[6], (0, 1, 1, 0, 1, 1))
        self.assertEqual(rows[8], (1, 0, 0, 0, 0, 1))

    def test_same_bytes_different_values(self):
        left = World(RULES[0], (0, 1, 1, 0))
        right = World(RULES[0], (1, 1, 1, 0))
        self.assertEqual(left.queries, right.queries)
        self.assertEqual(left.queries, ("ka,xb;yc\n", "ud;ve,wf\n"))
        self.assertEqual(left.truth(), (0, 0))
        self.assertEqual(right.truth(), (1, 1))
        self.assertEqual(left.values(), ("xb;yc", "wf"))
        self.assertEqual(right.values(), ("yc", "ve,wf"))
        self.assertEqual(extract(left.queries, [1, 0]), ("yc", "wf"))

    def test_queries_only_observe_selected_helpers(self):
        world = World((2, 3, 1, 1, 0), INPUTS[6])
        self.assertEqual(world.calls, [])
        self.assertEqual(world.check(3), 0)
        self.assertEqual(world.check(2), 1)
        for i in (3, 4, -1, False, 1.0, "1"):
            with self.assertRaises(ValueError):
                world.check(i)
        self.assertEqual(world.calls, [[3, 0], [2, 1]])

    def test_reject_noncanonical_or_malformed_rows(self):
        for row in ("a,b", "a,b,c\n", '"a",b\n', '"a,b\n', "a,b\nc,d\n", "a,b\r\n"):
            with self.assertRaises(ValueError):
                extract((row, "c,d\n"), (0, 0))
        with self.assertRaises(ValueError):
            extract(("a,b\n", "c,d\n"), (0,))
        with self.assertRaises(ValueError):
            extract(("a,b\n", "c,d\n"), (2, 0))
        with self.assertRaises(ValueError):
            World((0, 0, 1, 0, 1), INPUTS[0])


if __name__ == "__main__":
    unittest.main()
