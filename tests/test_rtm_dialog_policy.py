import unittest
from unittest.mock import Mock

from rtm_dialog_policy import Ledger, plan, step


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.book = {
            "labels": [[str(i), "!"] for i in range(4)],
            "first": [list("aabb")],
            "second": [[list("0111"), list("0001")]],
        }
        self.order = list(range(4))

    def tree(self, method):
        return plan(self.book, [1] * 4, self.order, method)

    def test_depends_on_branch(self):
        for rule in ("adaptive", "ec"):
            d = self.tree(rule)
            self.assertEqual([d.branches[a].action for a in "ab"], [0, 1])
            session = Mock()
            session.first.return_value = "b"
            session.second.return_value = "0"
            self.assertEqual(step(d, session), ([0, 1, 4, 2], ("b", "0")))
            session.first.assert_called_once_with(0)
            session.second.assert_called_once_with(1)

    def test_precommitment(self):
        d = self.tree("fixed")
        self.assertEqual(d.branches["b"].action, 0)
        self.assertEqual(d.branches["b"].leaves["1"], (12, 2))

    def test_joint_mode_sums_aliases(self):
        self.book["labels"][1] = self.book["labels"][0]
        self.book["first"] = [list("aaaa")]
        self.book["second"] = [[list("xxxx")]]
        d = plan(self.book, [3, 3, 5, 1], self.order)
        self.assertEqual(d.branches["a"].leaves["x"], (15, 0))

    def test_reversible(self):
        w = Ledger(self.tree("adaptive"))
        w.put(1, "a", "0")
        w.put(2, "b", "1")
        old = w.read(1)
        other = w.read(2)
        self.assertEqual(w.edit(1, "1"), "0")
        self.assertNotEqual(old, w.read(1))
        self.assertEqual(w.edit(1, "0"), "1")
        self.assertEqual(w.read(1), old)
        self.assertEqual(w.read(2), other)
        with self.assertRaises(KeyError):
            w.edit(1, "n/a")
        self.assertEqual(w.read(1), old)

    def test_bad_inputs(self):
        for w in ([1] * 3, [0] * 4):
            with self.assertRaises(ValueError):
                plan(self.book, w, self.order)
        with self.assertRaises(ValueError):
            self.tree("bad")
