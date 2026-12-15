"""Prospective, pseudonymous capture of paired schema forecasts and later outcomes."""

from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import hmac
import json
from math import isfinite
import os
from pathlib import Path
import re
import sqlite3
import stat
from tempfile import NamedTemporaryFile
from threading import Condition, Lock, Thread

from .decimal_json import canonical_decimal_json
from .ledger import ServiceError, canonical, safe_journal_mode, sqlite_connection, sqlite_transaction
from .memory import identifier, require, shape
from .versioned_execution import request_identity, valid_execution_receipt, valid_version


APP_ID = 0x52545331
TRACE_SCHEMA = "rtm/paired-field-traces/1"
PAIRED_TRACE_SCHEMA = "rtm/paired-field-traces/2"
HYPOTHESIS_COMPARISON = "hypothesis-vs-structural/1"
FALLBACK_COMPARISON = "structural-with-hypothesis-on-abstention/1"
VERSIONED_COMPARISON = "policy-version-fallback/1"
DISPATCH_COMPARISON = "policy-version-dispatch/1"
EXTERNAL_DISPATCH_COMPARISON = "policy-version-external-reference-dispatch/1"
RECEIPT_DISPATCH_COMPARISON = "policy-version-external-reference-receipt-dispatch/1"
LEARNED_RECEIPT_COMPARISON = "policy-version-learned-vs-hypothesis-receipt-dispatch/1"
EXTERNAL_COMPARISONS = (EXTERNAL_DISPATCH_COMPARISON, RECEIPT_DISPATCH_COMPARISON)
RECEIPT_COMPARISONS = (RECEIPT_DISPATCH_COMPARISON, LEARNED_RECEIPT_COMPARISON)
DISPATCH_COMPARISONS = (DISPATCH_COMPARISON, *EXTERNAL_COMPARISONS, LEARNED_RECEIPT_COMPARISON)
VERSIONED_COMPARISONS = (VERSIONED_COMPARISON, *DISPATCH_COMPARISONS)
FALLBACK_COMPARISONS = (FALLBACK_COMPARISON, VERSIONED_COMPARISON, DISPATCH_COMPARISON)
COMPARISONS = (HYPOTHESIS_COMPARISON, *FALLBACK_COMPARISONS, *EXTERNAL_COMPARISONS, LEARNED_RECEIPT_COMPARISON)
SHA256 = re.compile(r"[0-9a-f]{64}")
SHA1 = re.compile(r"[0-9a-f]{40}")
SOURCES = ("fixture", "public-replay", "customer-shadow")
PUBLIC = ("capture", "release_commit", "source_kind", "reference_sha256")


def now_utc():
    return datetime.now(timezone.utc)


def stamp(value):
    return value.isoformat(timespec="microseconds").replace("+00:00", "Z")


def time_from(value):
    require(isinstance(value, str) and "T" in value and value.endswith("Z") and len(value) <= 32,
            "Expected a UTC outcome timestamp.")
    try:
        return stamp(datetime.fromisoformat(value))
    except ValueError as exc:
        raise ServiceError(422, "invalid_input", "Expected a valid UTC outcome timestamp.") from exc


def hex_value(value, pattern=SHA256):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def capture_journal(db):
    current = db.execute("PRAGMA journal_mode").fetchone()[0].upper()
    allowed = safe_journal_mode(sqlite3.sqlite_version_info)
    if current == "WAL" and allowed != "WAL":
        raise RuntimeError("This WAL capture requires an SQLite build with the WAL reset fix.")
    return current, allowed


class ShadowWriter:
    def __init__(self, transaction):
        self.transaction = transaction
        self.pending = deque()
        self.ready = Condition()
        self.closed = False
        self.worker = Thread(target=self.run, name="rtm-shadow-writer", daemon=True)
        self.worker.start()

    def write(self, operation):
        reply = Future()
        with self.ready:
            if self.closed:
                raise ServiceError(503, "busy", "Capture storage is shutting down.")
            self.pending.append((operation, reply))
            self.ready.notify()
        return reply.result()

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()
        self.worker.join()

    def run(self):
        limit = 8
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                self.ready.wait_for(lambda: len(self.pending) >= limit or self.closed, timeout=.001)
                batch = [self.pending.popleft() for _ in range(min(limit, len(self.pending)))]
            results = []
            try:
                with self.transaction() as db:
                    for operation, _ in batch:
                        db.execute("SAVEPOINT capture_request")
                        try:
                            results.append((operation(db), None))
                        except ServiceError as exc:
                            db.execute("ROLLBACK TO capture_request")
                            results.append((None, exc))
                        db.execute("RELEASE capture_request")
            except Exception as exc:
                results = [(None, exc)] * len(batch)
            # The transaction has committed before any caller can act on a grant.
            for (_, reply), (value, error) in zip(batch, results, strict=True):
                if error is None:
                    reply.set_result(value)
                else:
                    reply.set_exception(error)


class ShadowCapture:
    def __init__(self, path, metadata, key):
        public = (*PUBLIC, "comparison") if isinstance(metadata, dict) and "comparison" in metadata else PUBLIC
        shape(metadata, (*public, "scopes", "timeout_ms"))
        self.comparison = metadata.get("comparison")
        require("comparison" not in metadata or self.comparison in COMPARISONS, "Unknown shadow comparison.")
        self.versioned = self.comparison in VERSIONED_COMPARISONS
        self.external_reference = self.comparison in EXTERNAL_COMPARISONS
        self.dispatch_required = self.comparison in DISPATCH_COMPARISONS
        self.receipt_required = self.comparison in RECEIPT_COMPARISONS
        self.learned_comparison = self.comparison == LEARNED_RECEIPT_COMPARISON
        storage_version = 5 if self.receipt_required else 4 if self.dispatch_required else (
            3 if self.versioned else 2 if self.comparison else 1)
        require(hex_value(metadata["capture"]) and hex_value(metadata["reference_sha256"])
                and hex_value(metadata["release_commit"], SHA1), "Invalid capture, reference, or release digest.")
        require(metadata["source_kind"] in SOURCES, "Invalid shadow traffic source.")
        timeout = metadata["timeout_ms"]
        require(type(timeout) is int and 1 <= timeout <= 60_000, "Invalid prediction timeout.")
        scopes = metadata["scopes"]
        require(isinstance(scopes, list) and 1 <= len(scopes) <= 128, "Expected an approved scope list.")
        self.scopes = frozenset(identifier(scope) for scope in scopes)
        require(len(scopes) == len(self.scopes), "Repeated capture scope.")
        require(isinstance(key, bytes) and len(key) == 32, "Expected a 32-byte capture key.")
        self.path = Path(path).resolve()
        self._writer = Lock()
        self._batch = None
        self.metadata = {field: metadata[field] for field in public}
        self.key, self.timeout = key, timedelta(milliseconds=timeout)
        binding = self.digest("settings", {**metadata, "scopes": sorted(self.scopes)})
        with os.fdopen(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600), "rb") as handle:
            mode = os.fstat(handle.fileno()).st_mode
            require(stat.S_ISREG(mode) and not stat.S_IMODE(mode) & 0o077, "Expected a private capture database file.")
        with sqlite_connection(self.path, readonly=True) as db:
            capture_journal(db)
        with self._write() as db:
            database_id = identity(db)
            if database_id == (0, 0) and not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE substr(name,1,7)!='sqlite_' LIMIT 1").fetchone():
                db.execute("""CREATE TABLE binding (metadata TEXT NOT NULL, digest TEXT NOT NULL)""")
                db.execute("""CREATE TABLE attempts (
                    event TEXT PRIMARY KEY, scope TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    started_at TEXT NOT NULL, deadline TEXT NOT NULL, reference_ppm INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', prediction_at TEXT, elapsed_ms REAL,
                    probability REAL, revision INTEGER, outcome INTEGER, outcome_at TEXT)""")
                if self.comparison:
                    db.execute("ALTER TABLE attempts ADD COLUMN candidate_status TEXT")
                    db.execute("ALTER TABLE attempts ADD COLUMN reference_probability REAL")
                if self.versioned:
                    db.execute("ALTER TABLE attempts ADD COLUMN expected_policy TEXT")
                    db.execute("ALTER TABLE attempts ADD COLUMN reported_policy TEXT")
                    db.execute("ALTER TABLE attempts ADD COLUMN execution_status TEXT DEFAULT 'pending'")
                    db.execute("ALTER TABLE attempts ADD COLUMN execution_at TEXT")
                if self.dispatch_required:
                    db.execute("ALTER TABLE attempts ADD COLUMN dispatch_at TEXT")
                if self.receipt_required:
                    db.execute("ALTER TABLE attempts ADD COLUMN expected_request TEXT")
                    db.execute("ALTER TABLE attempts ADD COLUMN receipt_verified INTEGER NOT NULL DEFAULT 0")
                if self.learned_comparison:
                    db.execute("CREATE TABLE learned_binding (digest TEXT NOT NULL)")
                    db.execute("ALTER TABLE attempts ADD COLUMN reference_kind TEXT")
                db.execute("INSERT INTO binding VALUES (?, ?)", (canonical(self.metadata), binding))
                db.execute(f"PRAGMA application_id={APP_ID}")
                db.execute(f"PRAGMA user_version={storage_version}")
            else:
                require_capture(db)
                stored = db.execute("SELECT metadata, digest FROM binding").fetchone()
                require(database_id[1] == storage_version
                        and stored == (canonical(self.metadata), binding), "The existing capture has a different binding.")
        with self._writer, sqlite_connection(self.path) as db:
            current, selected = capture_journal(db)
            if current != selected:
                actual = db.execute(f"PRAGMA journal_mode={selected}").fetchone()[0].upper()
                if actual != selected:
                    raise RuntimeError("SQLite could not enable the selected durable capture mode.")
        self.journal_mode = selected

    def bind_learned_memories(self, snapshots):
        require(self.learned_comparison and snapshots.keys() == self.scopes, "Expected the approved learned capture scopes.")
        digest = self.digest("learned-capture-binding/1", snapshots)
        with self._write() as db:
            existing = db.execute("SELECT digest FROM learned_binding").fetchall()
            if not existing:
                db.execute("INSERT INTO learned_binding VALUES (?)", (digest,))
            elif existing != [(digest,)]:
                raise ValueError("The learned capture model or scope binding changed.")

    @contextmanager
    def service_lifetime(self):
        if self.journal_mode != "WAL":
            yield
            return
        # The writer owns this connection until it finishes and is joined.
        with sqlite_connection(self.path, shared=True) as db:
            db.execute("SELECT 1 FROM binding").fetchall()
            writer = ShadowWriter(lambda: self._write(db))
            self._batch = writer
            try:
                yield
            finally:
                self._batch = None
                writer.close()

    @contextmanager
    def _write(self, connection=None):
        transaction = sqlite_connection(self.path, write=True) if connection is None else sqlite_transaction(connection)
        with self._writer, transaction as db:
            yield db

    def _commit(self, operation):
        writer = self._batch
        if writer is not None:
            return writer.write(operation)
        with self._write() as db:
            return operation(db)

    def digest(self, purpose, *parts, exact_decimals=False):
        encode = canonical_decimal_json if exact_decimals else canonical
        data = encode((TRACE_SCHEMA, self.metadata["capture"], purpose, *parts)).encode("ascii")
        return hmac.digest(self.key, data, "sha256").hex()

    def event_key(self, scope, event):
        if scope not in self.scopes:
            raise ServiceError(404, "shadow_scope_unavailable", "This scope is outside the registered capture.")
        require(hex_value(event), "Expected a 64-character opaque event identifier.")
        return self.digest("event", scope, event)

    def _expired(self, db, event, row, instant):
        if row["status"] == "pending" and instant >= row["deadline"]:
            db.execute("""UPDATE attempts SET status='error', prediction_at=started_at, elapsed_ms=? WHERE event=?""",
                       (self.timeout.total_seconds() * 1000, event))
            return self._row(db, event)
        return row

    @staticmethod
    def _row(db, event):
        db.row_factory = sqlite3.Row
        return db.execute("SELECT * FROM attempts WHERE event=?", (event,)).fetchone()

    def reserve(self, scope, request, *, exact_decimals=False):
        supplied_reference = not self.comparison or self.external_reference
        fields = ("event", "forecast")
        if supplied_reference:
            fields = (*fields, "reference_sha256", "reference_ppm")
        if self.versioned:
            fields = (*fields, "policy_version")
        if self.external_reference:
            fields = (*fields, "reference_policy_version")
        shape(request, fields)
        event = self.event_key(scope, request["event"])
        version = request.get("policy_version")
        require(not self.versioned or valid_version(version), "Expected an opaque tool policy version.")
        ppm = 0
        if supplied_reference:
            if request["reference_sha256"] != self.metadata["reference_sha256"]:
                raise ServiceError(409, "shadow_reference_changed", "The supplied comparator is not registered for this capture.")
            ppm = request["reference_ppm"]
            if self.external_reference and request["reference_policy_version"] != version:
                raise ServiceError(409, "shadow_reference_version_conflict", "The comparator must observe the forecast policy version.")
            if self.external_reference and ppm is None:
                ppm = -1
            else:
                require(type(ppm) is int and 0 <= ppm <= 1_000_000, "Expected a comparator probability in parts per million.")
        purpose = "forecast-exact-decimal/1" if exact_decimals else "forecast"
        expected_request = None
        if self.receipt_required:
            forecast = request["forecast"]
            require(isinstance(forecast, dict) and "payload" in forecast and isinstance(forecast.get("context"), dict),
                    "Receipt-bound forecasting requires a payload and context.")
        try:
            fingerprint = self.digest(purpose, scope, request, exact_decimals=exact_decimals)
            if self.receipt_required:
                raw_identity = request_identity(forecast["payload"], forecast["context"])
                expected_request = self.digest("tool-request/1", event, raw_identity)
        except (ValueError, RecursionError) as exc:
            raise ServiceError(422, "invalid_input", "Forecast input cannot be encoded for shadow replay.") from exc

        def write(db):
            current = now_utc()
            row = self._row(db, event)
            if row is not None:
                if not hmac.compare_digest(fingerprint, row["fingerprint"]):
                    raise ServiceError(409, "shadow_event_conflict", "The event identifies a different forecast attempt.")
                row = self._expired(db, event, row, stamp(current))
                if row["status"] == "pending":
                    raise ServiceError(409, "shadow_pending", "The forecast attempt is still in progress.")
                return event, receipt(row, replayed=True, external=self.external_reference)
            db.execute("""INSERT INTO attempts(event, scope, fingerprint, started_at, deadline, reference_ppm)
                          VALUES (?, ?, ?, ?, ?, ?)""",
                       (event, self.digest("scope", scope), fingerprint, stamp(current), stamp(current + self.timeout), ppm))
            if self.receipt_required:
                db.execute("UPDATE attempts SET expected_policy=?, expected_request=? WHERE event=?",
                           (self.digest("tool-policy/1", event, version), expected_request, event))
            elif self.versioned:
                db.execute("UPDATE attempts SET expected_policy=? WHERE event=?",
                           (self.digest("tool-policy/1", event, version), event))
            return event, None

        return self._commit(write)

    def finish(self, event, result):
        status = result["status"] if result is not None else "error"
        probability = result.get("probability") if result is not None else None
        revision = result.get("revision") if result is not None else None
        candidate_status = "structural" if self.external_reference and status == "predicted" else status
        reference = (result.get("reference_probability")
                     if self.comparison and not self.external_reference and result is not None else None)
        reference_kind = result.get("reference_status") if self.learned_comparison and result is not None else None
        if result is not None:
            internal_hypothesis = self.comparison and not (self.external_reference or self.learned_comparison)
            predicted = ("tentative", "certified") if internal_hypothesis else ("predicted",)
            if self.comparison in FALLBACK_COMPARISONS:
                predicted = (*predicted, "structural")
            valid = ((status in predicted and valid_probability(probability)) or (status == "abstained" and probability is None))
            valid = valid and (reference is None or valid_probability(reference))
            if self.learned_comparison:
                valid = valid and (reference_kind == "abstained" if reference is None
                                   else reference_kind in ("tentative", "certified"))
            if self.comparison in FALLBACK_COMPARISONS:
                valid = valid and ((reference is None and status != "structural")
                                   or (status == "structural" and probability == reference))
            if not valid or type(revision) is not int or not 0 <= revision < 2**63:
                status, probability, revision = "error", None, None
            elif status in predicted:
                status = "predicted"

        def write(db):
            current = now_utc()
            instant = stamp(current)
            row = self._expired(db, event, self._row(db, event), instant)
            if row["status"] != "pending":
                return receipt(row, replayed=True, external=self.external_reference)
            elapsed = (current - datetime.fromisoformat(row["started_at"])).total_seconds() * 1000
            saved_status, saved_probability, saved_revision = (
                (status, probability, revision) if elapsed >= 0 else ("error", None, None))
            basis = row["started_at"] if saved_status == "error" else instant
            db.execute("""UPDATE attempts SET status=?, prediction_at=?, elapsed_ms=?, probability=?, revision=?
                          WHERE event=?""", (saved_status, basis, max(0, elapsed), saved_probability, saved_revision, event))
            if self.comparison and saved_status != "error":
                db.execute("UPDATE attempts SET candidate_status=?, reference_probability=? WHERE event=?",
                           (candidate_status, reference, event))
                if self.learned_comparison:
                    db.execute("UPDATE attempts SET reference_kind=? WHERE event=?", (reference_kind, event))
            return receipt(self._row(db, event), replayed=False, external=self.external_reference)

        return self._commit(write)

    def outcome(self, scope, body):
        if self.versioned:
            return self._versioned_outcome(scope, body)
        shape(body, ("event", "outcome_at", "outcome"))
        event = self.event_key(scope, body["event"])
        label, seen = body["outcome"], time_from(body["outcome_at"])
        require(type(label) is int and label in (0, 1), "Expected an observed binary outcome.")

        def write(db):
            row = self._row(db, event)
            if row is None:
                raise ServiceError(404, "shadow_attempt_missing", "This event has no recorded forecast attempt.")
            current = stamp(now_utc())
            row = self._expired(db, event, row, current)
            if row["outcome_at"] is not None:
                if (label, seen) != (row["outcome"], row["outcome_at"]):
                    raise ServiceError(409, "shadow_outcome_conflict", "The recorded outcome differs.")
                return False
            if row["status"] == "pending" or not row["prediction_at"] < seen <= current:
                raise ServiceError(409, "shadow_outcome_order", "An observed result must follow the committed prediction.")
            db.execute("UPDATE attempts SET outcome=?, outcome_at=? WHERE event=?", (label, seen, event))
            return True

        return self._commit(write)

    def grant_dispatch(self, scope, body):
        if not self.dispatch_required:
            raise ServiceError(404, "shadow_dispatch_unavailable", "This capture does not issue execution grants.")
        shape(body, ("event", "policy_version"))
        event = self.event_key(scope, body["event"])
        require(valid_version(body["policy_version"]), "Expected an opaque tool policy version.")
        version = self.digest("tool-policy/1", event, body["policy_version"])

        def write(db):
            row = self._row(db, event)
            if row is None:
                raise ServiceError(404, "shadow_attempt_missing", "This event has no recorded forecast attempt.")
            current = stamp(now_utc())
            row = self._expired(db, event, row, current)
            if row["expected_policy"] != version:
                raise ServiceError(409, "shadow_policy_version_conflict", "This execution grant requires the forecast policy version.")
            if row["dispatch_at"] is not None or row["execution_at"] is not None:
                return False
            if row["status"] not in ("predicted", "abstained") or current < row["prediction_at"]:
                raise ServiceError(409, "shadow_dispatch_order", "An execution grant requires a committed forecast decision.")
            db.execute("UPDATE attempts SET dispatch_at=? WHERE event=?", (current, event))
            return True

        return self._commit(write)

    def execution_view(self, scope, event_id):
        if not self.dispatch_required:
            raise ServiceError(404, "shadow_execution_unavailable", "This capture does not expose execution records.")
        event = self.event_key(scope, event_id)
        with sqlite_connection(self.path, readonly=True) as db:
            row = self._row(db, event)
            if row is None:
                raise ServiceError(404, "shadow_attempt_missing", "This event has no recorded forecast attempt.")
            execution = row["execution_status"]
            if execution == "pending":
                execution = "awaiting_confirmation" if row["dispatch_at"] else "not_dispatched"
            status, probability = row["candidate_status"], row["probability"]
            if self.learned_comparison:
                status, probability = row["reference_kind"] or "error", row["reference_probability"]
            return {"execution": execution, "outcome": row["outcome"], "observed_at": stamp(now_utc()),
                    "forecast_status": status, "probability": probability}

    def _versioned_outcome(self, scope, body):
        require(isinstance(body, dict), "Expected a tool execution report.")
        status = body.get("status")
        require(status in ("completed", "policy_changed", "unverified"), "Unknown execution status.")
        fields = ("event", "outcome_at", "status")
        verify_receipt = self.receipt_required and status == "completed"
        if status != "unverified":
            fields = (*fields, "policy_version")
        if status == "completed":
            fields = (*fields, "outcome")
        if verify_receipt:
            fields = (*fields, "receipt")
        shape(body, fields)
        event = self.event_key(scope, body["event"])
        seen = time_from(body["outcome_at"])
        label, version = body.get("outcome"), body.get("policy_version")
        require(status != "completed" or type(label) is int and label in (0, 1), "Expected an observed binary outcome.")
        require(status == "unverified" or valid_version(version), "Expected an opaque tool policy version.")
        reported = self.digest("tool-policy/1", event, version) if version is not None else None
        if verify_receipt:
            evidence = body["receipt"]
            require(valid_execution_receipt(evidence), "Expected a complete provider execution receipt.")
            if (evidence["scope"], evidence["attempt"], evidence["policy_version"], evidence["outcome"]) != (
                    scope, body["event"], version, label):
                raise ServiceError(409, "shadow_execution_receipt_conflict", "The receipt differs from the execution report.")
            reported_request = self.digest("tool-request/1", event, evidence["request_sha256"])

        def write(db):
            row = self._row(db, event)
            if row is None:
                raise ServiceError(404, "shadow_attempt_missing", "This event has no recorded forecast attempt.")
            if verify_receipt and not hmac.compare_digest(row["expected_request"] or "", reported_request):
                raise ServiceError(409, "shadow_execution_receipt_conflict", "The receipt differs from the forecast request.")
            current = stamp(now_utc())
            row = self._expired(db, event, row, current)
            if row["execution_at"] is not None:
                previous = row["execution_status"], row["reported_policy"], row["outcome"], row["execution_at"]
                if previous != (status, reported, label, seen):
                    raise ServiceError(409, "shadow_outcome_conflict", "The recorded execution report differs.")
                return False
            if row["status"] == "pending" or not row["prediction_at"] < seen <= current:
                raise ServiceError(409, "shadow_outcome_order", "An execution report must follow the committed prediction.")
            if self.dispatch_required:
                dispatched = row["dispatch_at"]
                if (dispatched is None and status != "unverified") or (dispatched is not None and seen <= dispatched):
                    raise ServiceError(409, "shadow_dispatch_order", "A confirmed execution report must follow its execution grant.")
            if status != "unverified" and (reported == row["expected_policy"]) != (status == "completed"):
                raise ServiceError(409, "shadow_policy_version_conflict", "The execution version disagrees with the forecast.")
            db.execute("""UPDATE attempts SET execution_status=?, reported_policy=?, execution_at=?, outcome=?, outcome_at=?
                          WHERE event=?""",
                       (status, reported, seen, label, seen if status == "completed" else None, event))
            if verify_receipt:
                db.execute("UPDATE attempts SET receipt_verified=1 WHERE event=?", (event,))
            return True

        return self._commit(write)


def valid_probability(value):
    return type(value) in (float, int) and 0 <= value <= 1 and isfinite(value)


def reference_probability(row, *, external):
    if external:
        ppm = row["reference_ppm"]
        return None if ppm < 0 else ppm / 1_000_000
    return row["reference_probability"]


def pair_details(row, *, external=False):
    candidate = row["candidate_status"] or "error"
    reference = reference_probability(row, external=external)
    reference_status = "abstained" if reference is None else "predicted"
    if "reference_kind" in row.keys() and row["reference_kind"] is not None:
        reference_status = row["reference_kind"]
    if candidate == "error" and not external:
        reference_status = "error"
    return {"candidate_status": candidate, "reference_status": reference_status, "revision": row["revision"]}


def receipt(row, *, replayed, external=False):
    value = {"status": row["status"], "revision": row["revision"], "probability": row["probability"], "replayed": replayed}
    if "candidate_status" in row.keys():
        value.update(pair=pair_details(row, external=external), reference_probability=reference_probability(row, external=external))
    return value


def identity(db):
    return db.execute("PRAGMA application_id").fetchone()[0], db.execute("PRAGMA user_version").fetchone()[0]


def require_capture(db):
    app_id, version = identity(db)
    if app_id != APP_ID or version not in (1, 2, 3, 4, 5):
        raise RuntimeError("Expected an RTM shadow capture database.")
    return version


def export(path, output):
    """Write a stable paired trace without exposing secrets or raw tool inputs."""
    with sqlite_connection(path, readonly=True) as db:
        capture_journal(db)
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        version = require_capture(db)
        metadata = json.loads(db.execute("SELECT metadata FROM binding").fetchone()[0])
        paired = version >= 2
        versioned = version >= 3
        dispatch = version >= 4
        receipt_bound = version == 5
        if paired != ("comparison" in metadata) or (paired and metadata["comparison"] not in COMPARISONS):
            raise RuntimeError("Expected a consistent comparison binding.")
        if versioned != (metadata.get("comparison") in VERSIONED_COMPARISONS):
            raise RuntimeError("Expected a consistent policy-version binding.")
        if dispatch != (metadata.get("comparison") in DISPATCH_COMPARISONS):
            raise RuntimeError("Expected a consistent execution-grant binding.")
        if receipt_bound != (metadata.get("comparison") in RECEIPT_COMPARISONS):
            raise RuntimeError("Expected a consistent execution-receipt binding.")
        if metadata.get("comparison") == LEARNED_RECEIPT_COMPARISON:
            bindings = db.execute("SELECT digest FROM learned_binding").fetchall()
            if len(bindings) != 1 or not hex_value(bindings[0][0]):
                raise RuntimeError("The learned capture has no verified scope binding.")
        external = metadata.get("comparison") in EXTERNAL_COMPARISONS
        current = stamp(now_utc())
        counts = db.execute("""SELECT count(*), count(outcome), count(CASE WHEN status='pending' AND deadline>? THEN 1 END)
                              FROM attempts""", (current,)).fetchone()
        if counts[0] == 0 or counts[2]:
            raise RuntimeError("Capture has no attempts or has unfinished forecast attempts.")
        digest = sha256()
        with NamedTemporaryFile(dir=output.parent, prefix=".rtm-shadow-", delete=False) as handle:
            staged = Path(handle.name)
            try:
                def emit(record):
                    line = canonical(record).encode("ascii") + b"\n"
                    handle.write(line)
                    digest.update(line)

                header = {"schema": PAIRED_TRACE_SCHEMA if paired else TRACE_SCHEMA,
                          "source_kind": metadata["source_kind"], "release_commit": metadata["release_commit"]}
                if paired:
                    header["comparison"] = metadata["comparison"]
                emit(header)
                for row in db.execute("SELECT * FROM attempts ORDER BY started_at, event"):
                    expired = row["status"] == "pending"
                    elapsed = ((datetime.fromisoformat(row["deadline"]) - datetime.fromisoformat(
                        row["started_at"])).total_seconds() * 1000 if expired else row["elapsed_ms"])
                    record = {"event": row["event"], "scope": row["scope"], "status": "error" if expired else row["status"],
                              "prediction_at": row["started_at"] if expired else row["prediction_at"],
                              "elapsed_ms": elapsed, "rtm_probability": row["probability"],
                              "reference_probability": (reference_probability(row, external=external) if paired
                                                        else row["reference_ppm"] / 1_000_000),
                              "outcome": row["outcome"], "outcome_at": row["outcome_at"]}
                    if paired:
                        record["pair"] = pair_details(row, external=external)
                    if versioned:
                        record["execution"] = {"status": row["execution_status"], "policy_version": row["expected_policy"],
                                               "reported_version": row["reported_policy"], "reported_at": row["execution_at"]}
                    if dispatch:
                        record["execution"]["dispatch_at"] = row["dispatch_at"]
                    if receipt_bound:
                        verified = row["receipt_verified"]
                        if verified not in (0, 1) or verified != (row["execution_status"] == "completed"):
                            raise RuntimeError("Capture contains inconsistent execution receipt evidence.")
                        record["execution"]["receipt_verified"] = bool(verified)
                    emit(record)
                handle.flush()
                os.fsync(handle.fileno())
                os.link(staged, output)
            finally:
                staged.unlink()
    return {**metadata, "cases": counts[0], "labeled": counts[1], "tracesSha256": digest.hexdigest()}
