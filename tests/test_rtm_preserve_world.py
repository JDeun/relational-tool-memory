import unittest
from collections import Counter
from fnmatch import fnmatchcase

from rtm_preserve_world import EXTS, new


class FilterWorldTests(unittest.TestCase):
    def test_initial_observations_and_patterns(self):
        self.assertEqual(EXTS, ("csv", "log", "json", "md"))
        world = new(73, "linked")
        self.assertIsNone(world.mode)
        history = world.history()
        self.assertIsInstance(history, tuple)
        suffixes = []
        for i, row in enumerate(history):
            self.assertIsInstance(row, tuple)
            self.assertEqual(len(row), 5)
            self.assertEqual(sum(row[:4]), 1)
            self.assertTrue(all(type(k) is int and k in (0, 1) for k in row))
            own = EXTS[row.index(1)]
            suffixes.append(own)
            self.assertEqual(world.evaluate(i, "past." + own.upper()), row[-1])
            for name in ("x." + own, "x." + own.title(), ".CSV", "x.json.bak", "md"):
                actual = world.evaluate(i, name)
                expected = fnmatchcase(name.lower() if row[-1] else name, "*." + own)
                self.assertEqual(actual, int(expected))
        self.assertEqual(Counter(suffixes), Counter(EXTS * 2))
        self.assertEqual(world.used, 0)

    def test_changes_and_persistent_state(self):
        modes = set()
        for family in ("linked", "noisy"):
            for seed in (3, 7, 13):
                world = new(seed, family)
                initial = world.history()
                labels = [EXTS[row.index(1)] for row in initial]
                expected = [row[-1] for row in initial]
                seen = set()
                for _ in range(4):
                    anchor, report = world.next_alert()
                    self.assertNotIn(labels[anchor], seen)
                    seen.add(labels[anchor])
                    self.assertEqual(report, 1 - expected[anchor])
                    modes.add(world.mode)
                    for i, ext in enumerate(labels):
                        if (world.mode == "local" and i == anchor) or (
                            world.mode == "shared" and ext == labels[anchor]
                        ):
                            expected[i] ^= 1
                        self.assertEqual(
                            world.evaluate(i, "now." + ext.upper()), expected[i]
                        )
                        self.assertEqual(world.evaluate(i, "now." + ext), 1)
                    self.assertEqual(world.history(), initial)
                    self.assertEqual(world.used, 0)
                with self.assertRaises(StopIteration):
                    world.next_alert()
        self.assertEqual(modes, {"noise", "local", "shared"})

    def test_invalid_probes_are_atomic(self):
        world = new(35, "noisy")
        with self.assertRaises(ValueError):
            world.check(0, "verify.MD")
        world.next_alert()
        for tool in (True, 2.0, "1", 8, -1):
            with self.assertRaises(ValueError):
                world.check(tool, "verify.LOG")
        for name in ("verify.md", "verify.Md", "verify.LOG.bak", "past.LOG", None):
            with self.assertRaises(ValueError):
                world.check(0, name)
        self.assertEqual(world.used, 0)
        result = world.check(0, "verify.LOG")
        self.assertEqual(result, world.evaluate(0, "verify.LOG"))
        with self.assertRaises(ValueError):
            world.check(0, "verify.CSV")
        self.assertEqual(world.used, 1)
        world.check(1, "verify.LOG")
        with self.assertRaises(ValueError):
            world.check(2, "verify.LOG")
        self.assertEqual(world.used, 2)
        world.next_alert()
        self.assertEqual(world.used, 0)
        world.check(0, "verify.CSV")
        self.assertEqual(world.used, 1)

    def test_queries_do_not_change_the_future(self):
        left = new(92, "linked")
        right = new(92, "linked")
        self.assertEqual(left.history(), right.history())
        for turn in range(4):
            self.assertEqual(left.next_alert(), right.next_alert())
            self.assertEqual(left.mode, right.mode)
            left.check(turn, "verify.JSON")
            left.check(turn + 4, "verify.CSV")
            self.assertEqual(right.used, 0)
            for i in range(8):
                for ext in EXTS:
                    name = "test." + ext.upper()
                    self.assertEqual(left.evaluate(i, name), right.evaluate(i, name))
        with self.assertRaises(StopIteration):
            left.next_alert()
        self.assertEqual(left.used, 2)

    def test_invalid_family(self):
        with self.assertRaises(ValueError):
            new(19, "unavailable")
