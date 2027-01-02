"""Analytic checks against the in-memory SQLite transaction instrument."""

import sqlite3
import unittest
from itertools import product
from unittest.mock import patch

from rtm_repair_memodaydory_commit_tool import probe, target


class TransactionTool(unittest.TestCase):
    def test_profile_table(self):
        for profile in product(range(3), range(2), range(2)):
            f, c, u = profile
            allowed, deferred = f == 0, f != 1
            unchecked, ignored = bool(c), bool(u)
            cheap = (deferred, allowed, unchecked, ignored, allowed and unchecked)
            committed = (
                deferred,
                unchecked and allowed,
                unchecked,
                ignored,
                unchecked and ignored,
                allowed,
                deferred and unchecked,
                ignored,
            )
            for action, expected in ((probe, cheap), (target, committed)):
                for j, outcome in enumerate(expected):
                    with self.subTest(profile=profile, action=action.__name__, j=j):
                        self.assertIs(action(profile, j, 17), outcome)

    def test_commits_and_repairs_never_persist(self):
        for _ in range(2):
            self.assertTrue(target((2, 0, 0), 0, 41))
            self.assertFalse(target((2, 0, 0), 5, 41))
            self.assertTrue(target((0, 0, 0), 5, 41))
            self.assertFalse(target((1, 0, 0), 5, 41))
            self.assertTrue(probe((2, 0, 0), 0, 41))
            self.assertFalse(probe((2, 0, 0), 1, 41))

    def test_unknown_constraints_propagate(self):
        class Broken(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if sql.startswith("INSERT INTO child") and self.in_transaction:
                    parameters = ("initial", "free", "present", 1)
                return super().execute(sql, parameters)

        connection = sqlite3.connect(":memory:", isolation_level=None, factory=Broken)
        with patch.object(sqlite3, "connect", return_value=connection) as connect:
            with self.assertRaises(sqlite3.IntegrityError) as caught:
                probe((1, 0, 0), 3, 0)
            self.assertEqual(
                caught.exception.sqlite_errorcode, sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY
            )
            connect.assert_called_once_with(":memory:", isolation_level=None)
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_malformed_parameters(self):
        for profile in ((1, 0), (3, 0, 0), (0, 2, 0), (1, 0, -1), (0, 0, True)):
            with self.assertRaises(ValueError):
                target(profile, 0, 7)
        for action, j, salt in (
            (probe, 5, 0),
            (target, 8, 0),
            (probe, True, 0),
            (target, 1, -1),
            (target, 1, 2.0),
        ):
            with self.assertRaises(ValueError):
                action((0, 0, 0), j, salt)
