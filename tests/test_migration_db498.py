"""Small hand-picked fixtures for the SQLite migration interface."""

import sqlite3
import unittest

from rtm_migration_db498 import Migration


class MigrationTest(unittest.TestCase):
    def play(self, mode, moves, expected, seed=7, success=True):
        env = Migration(mode, seed)
        try:
            self.assertEqual([env.step(a) for a in moves], expected.split())
        finally:
            result = env.finish()
        self.assertEqual(result["success"], success)
        self.assertTrue(result["preserved"])
        if success:
            self.assertTrue(result["committed"])
            self.assertEqual(result["final"], result["target"])
            self.assertIsNone(result["restored"])
        return result

    def test_fast_commit_and_hidden_detachment(self):
        self.play("C", "RK", "ok ok")
        result = self.play("S", "RK", "ok ok", success=False)
        self.assertTrue(result["committed"])
        self.assertIsNone(result["restored"])
        self.assertNotEqual(result["target"], result["final"])
        self.assertEqual(sum(r[1] == 0 for r in result["target"][2:]), 1)
        self.assertGreater(sum(r[1] == 0 for r in result["final"][2:]), 1)

    def test_committed_target_is_rule_independent(self):
        for seed in (0, 1, 8, 25):
            result = [self.play(mode, "BMXK", "ok ok ok ok", seed) for mode in "CDIS"]
            self.assertTrue(all(r == result[0] for r in result))
            start, end = result[0]["initial"], result[0]["target"]
            self.assertEqual(sorted(r[-1] for r in start), sorted(r[-1] for r in end))
            (old,) = [k for k, v in start[:2] if v == 1]
            (new,) = [k for k, v in end[:2] if v == 1]
            self.assertNotEqual(old, new)
            self.assertEqual(
                end[2:], [[i, new if fk == old else fk, v] for i, fk, v in start[2:]]
            )
            self.assertIn(sum(fk == old for _, fk, _ in start[2:]), range(1, 5))

    def test_failed_commit_and_immediate_recovery(self):
        self.play("D", "RKMK", "ok error ok ok")
        self.play("I", "RBMXK", "error ok ok ok ok")

    def test_probe(self):
        for mode, observation in (("C", "linked"), ("D", "stale"), ("S", "null")):
            self.play(mode, "RPMK", f"ok {observation} ok ok")
        self.play("C", "RPK", "ok linked ok")
        env = Migration("S", 9)
        try:
            with self.assertRaises(ValueError):
                env.step("P")
            self.assertEqual(env.step("R"), "ok")
            self.assertEqual(env.step("P"), "null")
            with self.assertRaises(ValueError):
                env.step("P")
        finally:
            self.assertTrue(env.finish()["restored"])

    def test_child_first(self):
        self.play("D", "MRK", "ok ok ok")
        for mode in "CIS":
            self.play(mode, "MBMXK", "error ok ok ok ok")
        self.play("C", "MRK", "error ok ok")
        self.play("S", "MRPMK", "error ok null ok ok")
        self.play("I", "MRBMXK", "error error ok ok ok ok")

    def test_rollback(self):
        for mode, moves, expected in (
            ("C", "R", "ok"),
            ("D", "RK", "ok error"),
            ("I", "RBM", "error ok ok"),
            ("S", "RP", "ok null"),
            ("D", "M", "ok"),
            ("I", "", ""),
        ):
            result = self.play(mode, moves, expected, success=False)
            self.assertFalse(result["committed"])
            self.assertTrue(result["restored"])
            self.assertEqual(result["initial"], result["final"])

    def test_non_fk_errors_propagate(self):
        env = Migration("D", 11)
        try:
            self.assertEqual(env.step("B"), "ok")
            with self.assertRaises(sqlite3.IntegrityError):
                env.step("B")
        finally:
            self.assertTrue(env.finish()["restored"])
