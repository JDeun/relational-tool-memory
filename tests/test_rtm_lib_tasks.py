import unittest

from rtm_lib_tasks import partitions, transitions


class Prefix(unittest.TestCase):
    def test_together(self):
        seq = list(map(frozenset, ["a", "abc", "bd", "acd"]))
        items = list(transitions(seq))
        self.assertEqual([r[2] for r in items], [set("bc"), {"d"}, set()])
        self.assertEqual(items[0][1], {"a"})
        self.assertEqual(items[1][1], set("abc"))
        self.assertEqual(items[2][1], set("abcd"))

    def test_held_out(self):
        seq = {"trainA": {"aa": [set("a")], "bb": [set("b")]}, "testA": {"zz": []}}
        self.assertEqual(list(next(partitions(seq, "A", True))[0]), ["bb"])
        self.assertEqual(list(next(partitions(seq, "A", False))[0]), ["aa", "bb"])
        seq["testA"]["aa"] = []
        with self.assertRaises(ValueError):
            list(partitions(seq, "A", False))
