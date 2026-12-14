"""Prospective, pseudonymous capture of paired schema forecasts and later outcomes."""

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

from .decimal_json import canonical_decimal_json
from .ledger import ServiceError, canonical, sqlite_connection
from .memory import identifier, require, shape


APP_ID = 0x52545331
TRACE_SCHEMA = "rtm/paired-field-traces/1"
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


class ShadowCapture:
    def __init__(self, path, metadata, key):
        shape(metadata, (*PUBLIC, "scopes", "timeout_ms"))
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
        self.metadata = {field: metadata[field] for field in PUBLIC}
        self.key, self.timeout = key, timedelta(milliseconds=timeout)
        binding = self.digest("settings", {**metadata, "scopes": sorted(self.scopes)})
        with os.fdopen(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600), "rb") as handle:
            mode = os.fstat(handle.fileno()).st_mode
            require(stat.S_ISREG(mode) and not stat.S_IMODE(mode) & 0o077, "Expected a private capture database file.")
        with sqlite_connection(self.path, write=True) as db:
            database_id = identity(db)
            if database_id == (0, 0) and not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE substr(name,1,7)!='sqlite_' LIMIT 1").fetchone():
                db.execute("""CREATE TABLE binding (metadata TEXT NOT NULL, digest TEXT NOT NULL)""")
                db.execute("""CREATE TABLE attempts (
                    event TEXT PRIMARY KEY, scope TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    started_at TEXT NOT NULL, deadline TEXT NOT NULL, reference_ppm INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', prediction_at TEXT, elapsed_ms REAL,
                    probability REAL, revision INTEGER, outcome INTEGER, outcome_at TEXT)""")
                db.execute("INSERT INTO binding VALUES (?, ?)", (canonical(self.metadata), binding))
                db.execute(f"PRAGMA application_id={APP_ID}")
                db.execute("PRAGMA user_version=1")
            else:
                require_capture(db)
                stored = db.execute("SELECT metadata, digest FROM binding").fetchone()
                require(stored == (canonical(self.metadata), binding), "The existing capture has a different binding.")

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
        shape(request, ("event", "reference_sha256", "reference_ppm", "forecast"))
        event = self.event_key(scope, request["event"])
        if request["reference_sha256"] != self.metadata["reference_sha256"]:
            raise ServiceError(409, "shadow_reference_changed", "The supplied comparator is not registered for this capture.")
        ppm = request["reference_ppm"]
        require(type(ppm) is int and 0 <= ppm <= 1_000_000, "Expected a comparator probability in parts per million.")
        purpose = "forecast-exact-decimal/1" if exact_decimals else "forecast"
        try:
            fingerprint = self.digest(purpose, scope, request, exact_decimals=exact_decimals)
        except (ValueError, RecursionError) as exc:
            raise ServiceError(422, "invalid_input", "Forecast input cannot be encoded for shadow replay.") from exc
        with sqlite_connection(self.path, write=True) as db:
            current = now_utc()
            row = self._row(db, event)
            if row is not None:
                if not hmac.compare_digest(fingerprint, row["fingerprint"]):
                    raise ServiceError(409, "shadow_event_conflict", "The event identifies a different forecast attempt.")
                row = self._expired(db, event, row, stamp(current))
                if row["status"] == "pending":
                    raise ServiceError(409, "shadow_pending", "The forecast attempt is still in progress.")
                return event, receipt(row, replayed=True)
            db.execute("""INSERT INTO attempts(event, scope, fingerprint, started_at, deadline, reference_ppm)
                          VALUES (?, ?, ?, ?, ?, ?)""",
                       (event, self.digest("scope", scope), fingerprint, stamp(current), stamp(current + self.timeout), ppm))
        return event, None

    def finish(self, event, result):
        status = result["status"] if result is not None else "error"
        probability = result.get("probability") if result is not None else None
        revision = result.get("revision") if result is not None else None
        if result is not None:
            valid = ((status == "predicted" and type(probability) in (float, int)
                      and isfinite(probability) and 0 <= probability <= 1)
                     or (status == "abstained" and probability is None))
            if not valid or type(revision) is not int or not 0 <= revision < 2**63:
                status, probability, revision = "error", None, None
        with sqlite_connection(self.path, write=True) as db:
            current = now_utc()
            instant = stamp(current)
            row = self._expired(db, event, self._row(db, event), instant)
            if row["status"] != "pending":
                return receipt(row, replayed=True)
            elapsed = (current - datetime.fromisoformat(row["started_at"])).total_seconds() * 1000
            if elapsed < 0:
                status, probability, revision = "error", None, None
            basis = row["started_at"] if status == "error" else instant
            db.execute("""UPDATE attempts SET status=?, prediction_at=?, elapsed_ms=?, probability=?, revision=?
                          WHERE event=?""", (status, basis, max(0, elapsed), probability, revision, event))
            return receipt(self._row(db, event), replayed=False)

    def outcome(self, scope, body):
        shape(body, ("event", "outcome_at", "outcome"))
        event = self.event_key(scope, body["event"])
        label, seen = body["outcome"], time_from(body["outcome_at"])
        require(type(label) is int and label in (0, 1), "Expected an observed binary outcome.")
        with sqlite_connection(self.path, write=True) as db:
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


def receipt(row, *, replayed):
    return {"status": row["status"], "revision": row["revision"], "probability": row["probability"], "replayed": replayed}


def identity(db):
    return db.execute("PRAGMA application_id").fetchone()[0], db.execute("PRAGMA user_version").fetchone()[0]


def require_capture(db):
    if identity(db) != (APP_ID, 1):
        raise RuntimeError("Expected an RTM shadow capture database.")


def export(path, output):
    """Write a stable paired trace without exposing secrets or raw tool inputs."""
    with sqlite_connection(path, readonly=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        require_capture(db)
        metadata = json.loads(db.execute("SELECT metadata FROM binding").fetchone()[0])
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

                emit({"schema": TRACE_SCHEMA, "source_kind": metadata["source_kind"],
                      "release_commit": metadata["release_commit"]})
                for row in db.execute("SELECT * FROM attempts ORDER BY started_at, event"):
                    expired = row["status"] == "pending"
                    elapsed = ((datetime.fromisoformat(row["deadline"]) - datetime.fromisoformat(
                        row["started_at"])).total_seconds() * 1000 if expired else row["elapsed_ms"])
                    emit({"event": row["event"], "scope": row["scope"], "status": "error" if expired else row["status"],
                          "prediction_at": row["started_at"] if expired else row["prediction_at"],
                          "elapsed_ms": elapsed, "rtm_probability": row["probability"],
                          "reference_probability": row["reference_ppm"] / 1_000_000,
                          "outcome": row["outcome"], "outcome_at": row["outcome_at"]})
                handle.flush()
                os.fsync(handle.fileno())
                os.link(staged, output)
            finally:
                staged.unlink()
    return {**metadata, "cases": counts[0], "labeled": counts[1], "tracesSha256": digest.hexdigest()}
