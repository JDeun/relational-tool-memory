from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import RLock
from unittest import TestCase

from torch import nn

from rtm_model.qwen import PersistentRTM
from rtm_model.schema_journal import SchemaJournal
from rtm_model.schema_memory import SchemaRTM
from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import Ledger, ServiceError, safe_journal_mode


class FakeReader(nn.Module):
    scope = "reader"
    weights_digest = "fixture"

    def decode_schema_outcomes(self):
        return 0.1, 0.9

    def prepare_instrument_ranking(self, ledger, purpose, descriptions):
        return sorted(range(len(descriptions)), key=lambda index: descriptions[index] != "limit")


class CalibrationReader:
    prepare_schema_outcomes = PersistentRTM.prepare_schema_outcomes
    prepare_instrument_ranking = PersistentRTM.prepare_instrument_ranking

    def __init__(self, identity):
        self._schema_calibration_identity = identity
        self._schema_scores = None
        self._lock = RLock()
        self.weights_digest = "fixture"
        self.calls = 0

    def decode_schema_outcomes(self):
        self.calls += 1
        return 0.1, 0.9

    def rank_instruments(self, purpose, descriptions):
        self.calls += 1
        return list(reversed(range(len(descriptions))))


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

    def test_calibration_reuses_only_intact_values_for_an_exact_model_binding(self):
        ledger = Ledger(self.path)
        first = CalibrationReader("model-a")
        self.assertEqual(first.prepare_schema_outcomes(ledger), "computed")
        self.assertEqual(first.calls, 1)
        restart = CalibrationReader("model-a")
        self.assertEqual(restart.prepare_schema_outcomes(Ledger(self.path)), "restored")
        self.assertEqual(restart._schema_scores, (0.1, 0.9))
        self.assertEqual(restart.calls, 0)
        changed = CalibrationReader("model-b")
        self.assertEqual(changed.prepare_schema_outcomes(ledger), "computed")
        self.assertEqual(changed.calls, 1)
        with ledger.connect(write=True) as db:
            db.execute("UPDATE schema_calibrations SET payload='[0.2,0.8]'")
        self.assertEqual(CalibrationReader("model-a").prepare_schema_outcomes(ledger), "computed")
        with ledger.connect() as db:
            keys = db.execute("SELECT cache_key FROM schema_calibrations").fetchall()
        for (key,) in keys:
            ledger.save_calibration(key, [0.8, 0.2])
        self.assertEqual(CalibrationReader("model-a").prepare_schema_outcomes(ledger), "computed")

    def test_live_measurement_ticket_and_evidence_survive_only_as_intended(self):
        ledger = Ledger(self.path)
        grid = [self.grid[2], self.grid[2], self.grid[0], self.grid[0]]
        catalog = {"purpose": "Choose a limit", "channels": {"a": "unrelated", "b": "limit"}}
        reader = FakeReader()
        cases = {name: (self.schema, SchemaRTM(reader, self.schema.digest, grid, scope=name, instrumentation=catalog))
                 for name in ("one", "two")}
        journal = SchemaJournal(ledger, cases)
        self.assertIsNone(journal.measurement_plan("one")["plan"])
        for name in cases:
            journal.append(name, self.event("a", 0, point=0, rejected=1))
            journal.append(name, self.event("b", 1, point=1, rejected=0))
        self.assertEqual(journal.forecast("one", grid[0]), (2, None))
        plan = journal.measurement_plan("one")["plan"]
        self.assertEqual(plan["instrument"], "b")
        receipt = self.event("reading", 2, "measure", instrument="b", values=[1, 3, 1, 3],
                             plan_sha256=plan["plan_sha256"])
        with self.assertRaises(ServiceError) as foreign:
            journal.append("two", receipt)
        self.assertEqual(foreign.exception.code, "stale_measurement")
        restart = SchemaJournal(ledger, cases)
        with self.assertRaises(ServiceError) as stale_process:
            restart.append("one", receipt)
        self.assertEqual(stale_process.exception.code, "stale_measurement")
        self.assertEqual(journal.append("one", receipt), (3, True))
        self.assertEqual(restart.append("one", receipt), (3, False))
        self.assertEqual(restart.forecast("one", grid[0], {"b": 1}), (3, 0.9))
        self.assertEqual(restart.forecast("one", grid[0], {"b": 3}), (3, 0.1))
        self.assertEqual(restart.forecast("one", grid[0], {"b": 5}), (3, None))
        self.assertEqual(restart.forecast("one", grid[0]), (3, None))
        self.assertEqual(restart.audit(), {"one": 3, "two": 2})
        self.assertEqual(restart.append("one", self.event("withdraw", 3, "unmeasure", instrument="b")), (4, True))
        self.assertEqual(restart.forecast("one", grid[0]), (4, None))
        self.assertEqual(restart.audit(), {"one": 4, "two": 2})

    def test_cached_instrument_ranking_binds_model_purpose_and_ordered_descriptions(self):
        ledger = Ledger(self.path)
        descriptions = ("exterior color", "allowed size")
        reader = CalibrationReader("fixture")
        self.assertEqual(reader.prepare_instrument_ranking(ledger, "purpose", descriptions), [1, 0])
        self.assertEqual(reader.calls, 1)
        reopened = CalibrationReader("fixture")
        self.assertEqual(reopened.prepare_instrument_ranking(Ledger(self.path), "purpose", descriptions), [1, 0])
        self.assertEqual(reopened.calls, 0)
        reopened.prepare_instrument_ranking(ledger, "new purpose", descriptions)
        reopened.prepare_instrument_ranking(ledger, "purpose", descriptions[::-1])
        self.assertEqual(reopened.calls, 2)
        changed = CalibrationReader("new model")
        changed.prepare_instrument_ranking(ledger, "purpose", descriptions)
        self.assertEqual(changed.calls, 1)
        with ledger.connect(write=True) as db:
            db.execute("UPDATE schema_calibrations SET digest='malformed'")
        reopened.prepare_instrument_ranking(ledger, "purpose", descriptions)
        self.assertEqual(reopened.calls, 3)
