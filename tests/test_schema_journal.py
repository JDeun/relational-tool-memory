from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from torch import nn

from rtm_model.schema_journal import SchemaJournal
from rtm_model.schema_memory import SchemaRTM
from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import Ledger, ServiceError, safe_journal_mode


class FakeReader(nn.Module):
    scope = "reader"
    weights_digest = "fixture"

    def decode_schema_outcomes(self):
        return 0.1, 0.9


class DurableSchemas(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "journal.sqlite3"
        self.schema = ToolSchema({"type": "integer"})
        self.grid = [self.schema.measure(i, context={}) for i in range(4)]

    def journal(self, *, create=True):
        model = FakeReader()
        cases = {name: (self.schema, SchemaRTM(model, self.schema.digest, self.grid, scope=name))
                 for name in ("one", "two")}
        return SchemaJournal(Ledger(self.path), cases, create=create)

    def event(self, identity, revision, kind="observe", **fields):
        return {"event_id": identity, "expected_revision": revision, "schema_sha256": self.schema.digest,
                "type": kind, "source": "unit", **fields}

    def test_cross_instance_reads_observe_commits_and_replay_after_restart(self):
        left, right = self.journal(), self.journal()
        first = self.event("observed", 0, point=0, rejected=0)
        self.assertEqual(right.forecast("one", self.grid[0]), (0, None))
        self.assertEqual(left.append("one", first), (1, True))
        self.assertEqual(right.forecast("one", self.grid[0]), (1, 0.1))
        self.assertEqual(right.forecast("two", self.grid[0]), (0, None))
        self.assertEqual(right.append("one", first), (1, False))
        with self.assertRaises(ServiceError) as raised:
            right.append("one", {**first, "rejected": 1})
        self.assertEqual(raised.exception.code, "event_conflict")

        correction = self.event("correction", 1, "correct", target="observed", rejected=1)
        self.assertEqual(right.append("one", correction), (2, True))
        restarted = self.journal(create=False)
        self.assertEqual(restarted.forecast("one", self.grid[0]), (2, 0.9))
        self.assertEqual(restarted.audit(), {"one": 2, "two": 0})

    def test_plan_binds_scope_and_database_revision(self):
        journal = self.journal()
        first = self.event("initial", 0, point=0, rejected=0)
        for name in ("one", "two"):
            journal.append(name, first)
        probe = journal.plan("one")["plan"]
        self.assertIsNotNone(probe)
        receipt = self.event("intervention", 1, "probe", point=probe["point"], rejected=1,
                             plan_sha256=probe["plan_sha256"])
        with self.assertRaises(ServiceError) as raised:
            journal.append("two", receipt)
        self.assertEqual(raised.exception.code, "stale_probe")
        self.assertEqual(journal.append("one", receipt), (2, True))
        repeated = {**receipt, "event_id": "other-intervention"}
        with self.assertRaises(ServiceError) as raised:
            journal.append("one", repeated)
        self.assertEqual(raised.exception.code, "stale_revision")

    def test_storage_does_not_use_wal_on_unfixed_sqlite(self):
        ledger = self.journal().ledger
        self.assertEqual(safe_journal_mode((3, 50, 4)), "DELETE")
        self.assertEqual(safe_journal_mode((3, 50, 7)), "WAL")
        self.assertEqual(safe_journal_mode((3, 51, 3)), "WAL")
        with ledger.connect() as connection:
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0].upper(),
                             safe_journal_mode(sqlite3.sqlite_version_info))
            self.assertEqual(connection.execute("PRAGMA synchronous").fetchone(), (3,))

    def test_scope_registration_rolls_back_if_one_manifest_conflicts(self):
        journal = self.journal()
        reader = FakeReader()
        cases = {"new": (self.schema, SchemaRTM(reader, self.schema.digest, self.grid, scope="new")),
                 "one": (self.schema, SchemaRTM(reader, self.schema.digest, self.grid[1:], scope="one"))}
        with self.assertRaises(ServiceError) as raised:
            SchemaJournal(journal.ledger, cases)
        self.assertEqual(raised.exception.code, "schema_conflict")
        with self.assertRaises(ServiceError) as absent:
            journal.ledger.initial("new")
        self.assertEqual(absent.exception.code, "unknown_memory")
