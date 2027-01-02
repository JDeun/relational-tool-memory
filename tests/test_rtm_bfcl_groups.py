import unittest

from rtm_bfcl_groups import audit, groups


def tool(name, description, params=None):
    return {
        "name": name,
        "description": description,
        "parameters": {} if params is None else params,
    }


def question(text, *tools):
    return {"question": text, "function": list(tools)}


class GroupsTest(unittest.TestCase):
    def test_transitive_minimum_through_all_three_keys(self):
        rows = [
            question("First", tool("A map", "different")),
            question("Else", tool("b", "distance", {"x": "NUMBER", "y": 5})),
            question(
                [{"Q": "Third Day"}], tool("c", "DistanCe", {"y": 5, "x": "number"})
            ),
            question("Isolated", tool("d", "distance")),
            question(
                [{"Q": " THIRD  DAY\n"}], tool("new", "fifth"), tool("a\tMap ", "last")
            ),
        ]
        self.assertEqual(groups(rows), [0, 0, 0, 3, 0])
        self.assertEqual(groups(rows[::-1]), [0, 1, 0, 0, 0])

    def test_distinct_values_and_namespaces(self):
        rows = [
            question(["Q", "r"], tool("a", "tool", {"X": ["a", "b"]})),
            question(["r", "Q"], tool("b", "tool", {"x": ["a", "b"]})),
            question("a", tool("c", "tool", {"X": ["b", "a"]})),
            question("tool", tool("d", "different", {"X": ["a", "b"]})),
        ]
        self.assertEqual(groups(rows), list(range(4)))

    def test_tiny_inventory_rejected(self):
        self.assertEqual(groups([]), [])
        with self.assertRaises(ValueError):
            audit([question("q", tool("x", "description"))])
        with self.assertRaises(ValueError):
            groups([question("q", tool("  ", "missing name"))])
