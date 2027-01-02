import unittest

from rtm_bridge_store import audit, observe


class Authority(unittest.TestCase):
    def test_binding(self):
        v = ["O'Brian", "B"]
        a = audit("A", "k", v, *v)
        b = audit("A", "k", v[::-1], *v)
        self.assertEqual([x[1] for x in a], [0, 1, 0, 1])
        self.assertEqual([x[1] for x in b], [1, 0, 1, 0])

    def test_reject(self):
        with self.assertRaises(ValueError):
            audit("A", "k", ["old", "new"], "other", "new")

    def test_no_endpoint(self):
        e, r = observe({"subject": "A", "relation": "letter", "names": [["Z", "Y"]]})
        self.assertEqual(r, ["Z", "Y", "Z", "Y"])
        self.assertEqual([op for op, _ in e], ["read", "change", "undo", "redo"])
