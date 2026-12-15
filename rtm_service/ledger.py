from contextlib import closing, contextmanager, nullcontext
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3


SCHEMA = 1
APPLICATION_ID = 0x52544d31


class ServiceError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=8192)
def _receipt_source(identity, payload, digest):
    # Exact row bytes and the digest are both part of the cache key.
    if sha256(payload.encode()).hexdigest() != digest:
        return None
    event = json.loads(payload)
    if event.get("event_id") == identity and event.get("type") in ("observe", "probe", "temporal_result"):
        return event["source"]
    return None


def safe_journal_mode(version):
    major, minor, patch = version
    fixed_backport = major == 3 and ((minor == 44 and patch >= 6) or (minor == 50 and patch >= 7))
    return "WAL" if version >= (3, 51, 3) or fixed_backport else "DELETE"


@contextmanager
def sqlite_errors():
    try:
        yield
    except sqlite3.OperationalError as exc:
        if (exc.sqlite_errorcode & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise ServiceError(503, "busy", "Storage is busy. Retry shortly.") from exc
        raise


@contextmanager
def sqlite_transaction(db):
    with sqlite_errors():
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.commit()
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise


@contextmanager
def sqlite_connection(path, *, write=False, readonly=False, shared=False):
    target = Path(path).resolve().as_uri() + "?mode=ro" if readonly else path
    with sqlite_errors(), closing(sqlite3.connect(target, uri=readonly, timeout=5, isolation_level=None,
                                                 check_same_thread=not shared)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=EXTRA")
        with sqlite_transaction(db) if write else nullcontext(db):
            yield db


class Ledger:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        with self.connect() as db:
            self.schema_version(db)
            mode = safe_journal_mode(sqlite3.sqlite_version_info)
            selected = db.execute(f"PRAGMA journal_mode={mode}").fetchone()[0]
            if selected.upper() != mode:
                raise RuntimeError("SQLite could not enable the selected durable journal mode.")
        with self.connect(write=True) as db:
            version = self.schema_version(db)
            db.execute("""CREATE TABLE IF NOT EXISTS memories (
                name TEXT PRIMARY KEY, original TEXT NOT NULL, revision INTEGER NOT NULL, state TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                name TEXT NOT NULL REFERENCES memories(name), revision INTEGER NOT NULL, event_id TEXT NOT NULL,
                digest TEXT NOT NULL, payload TEXT NOT NULL, recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (name, revision), UNIQUE (name, event_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS schema_calibrations (
                cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, digest TEXT NOT NULL)""")
            if version == 0:
                db.execute("PRAGMA user_version=1")
                db.execute(f"PRAGMA application_id={APPLICATION_ID}")

    @staticmethod
    def schema_version(db):
        version = db.execute("PRAGMA user_version").fetchone()[0]
        app = db.execute("PRAGMA application_id").fetchone()[0]
        if (app, version) == (APPLICATION_ID, SCHEMA):
            return version
        existing = db.execute("SELECT 1 FROM sqlite_master WHERE substr(name,1,7)!='sqlite_' LIMIT 1").fetchone()
        if (app, version) == (0, 0) and existing is None:
            return 0
        raise RuntimeError("Database is not an empty file or a supported RTM ledger.")

    def connect(self, *, write=False):
        return sqlite_connection(self.path, write=write)

    def create(self, name, fields, probe_fields):
        manifest = {"fields": fields, "probe_fields": probe_fields}
        with self.connect(write=True) as db:
            return self._create(db, name, manifest, {**manifest, "observations": {}, "probes": {}})

    def create_snapshots(self, snapshots):
        with self.connect(write=True) as db:
            for name, snapshot in snapshots.items():
                self._create(db, name, snapshot, snapshot)

    def read_calibration(self, key):
        with self.connect() as db:
            row = db.execute("SELECT payload, digest FROM schema_calibrations WHERE cache_key=?", (key,)).fetchone()
        if row is None:
            return None
        payload, digest = row
        if not isinstance(payload, str) or sha256(canonical([key, payload]).encode()).hexdigest() != digest:
            return None
        try:
            return json.loads(payload)
        except ValueError:
            return None

    def save_calibration(self, key, scores):
        payload = canonical(scores)
        digest = sha256(canonical([key, payload]).encode()).hexdigest()
        with self.connect(write=True) as db:
            db.execute("""INSERT INTO schema_calibrations VALUES (?, ?, ?)
                       ON CONFLICT(cache_key) DO UPDATE SET payload=excluded.payload, digest=excluded.digest""",
                       (key, payload, digest))

    @staticmethod
    def _create(db, name, original, initial):
        manifest, state = canonical(original), canonical(initial)
        row = db.execute("SELECT original, revision FROM memories WHERE name=?", (name,)).fetchone()
        if row:
            if row[0] != manifest:
                raise ServiceError(409, "schema_conflict", "Memory already has a different initial schema.")
            return row[1], False
        db.execute("INSERT INTO memories VALUES (?, ?, 0, ?)", (name, manifest, state))
        return 0, True

    @staticmethod
    def read(db, name, *, known_revision=None):
        row = db.execute("SELECT revision, CASE WHEN revision=? THEN NULL ELSE state END FROM memories WHERE name=?",
                         (known_revision, name)).fetchone()
        if row is None:
            raise ServiceError(404, "unknown_memory", "Memory does not exist.")
        revision, state = row
        return revision, None if revision == known_revision else json.loads(state)

    def get(self, name, *, known_revision=None):
        with self.connect() as db:
            return self.read(db, name, known_revision=known_revision)

    def initial(self, name):
        with self.connect() as db:
            row = db.execute("SELECT original FROM memories WHERE name=?", (name,)).fetchone()
        if row is None:
            raise ServiceError(404, "unknown_memory", "Memory does not exist.")
        return json.loads(row[0])

    def append(self, name, event, apply):
        event_id, expected = event["event_id"], event["expected_revision"]
        payload = canonical(event)
        digest = sha256(payload.encode()).hexdigest()
        with self.connect(write=True) as db:
            duplicate = db.execute("SELECT revision, digest FROM events WHERE name=? AND event_id=?",
                                   (name, event_id)).fetchone()
            if duplicate:
                if digest != duplicate[1]:
                    raise ServiceError(409, "event_conflict", "Event ID already binds a different request.")
                return duplicate[0], False
            revision, state = self.read(db, name)
            if revision != expected:
                raise ServiceError(409, "stale_revision", f"Current memory revision is {revision}.")
            apply(state, event, revision)
            revision += 1
            db.execute("INSERT INTO events(name, revision, event_id, digest, payload) VALUES (?, ?, ?, ?, ?)",
                       (name, revision, event_id, digest, payload))
            db.execute("UPDATE memories SET revision=?, state=? WHERE name=?", (revision, canonical(state), name))
        return revision, True

    def history(self, name, after, limit):
        with self.connect() as db:
            if db.execute("SELECT 1 FROM memories WHERE name=?", (name,)).fetchone() is None:
                raise ServiceError(404, "unknown_memory", "Memory does not exist.")
            rows = db.execute("""SELECT revision, recorded_at, payload FROM events
                               WHERE name=? AND revision>? ORDER BY revision LIMIT ?""", (name, after, limit)).fetchall()
        return [{"revision": revision, "recorded_at": timestamp, "event": json.loads(payload)}
                for revision, timestamp, payload in rows]

    def receipt_sources(self, name, revision, identities):
        if not identities:
            return {}
        placeholders = ",".join("?" for _ in identities)
        with self.connect() as db:
            rows = db.execute(f"""SELECT event_id, payload, digest FROM events
                                   WHERE name=? AND revision<=? AND event_id IN ({placeholders})""",
                              (name, revision, *identities)).fetchall()
        sources = {}
        for identity, payload, digest in rows:
            if (source := _receipt_source(identity, payload, digest)) is not None:
                sources[identity] = source
        return sources

    def ready(self):
        with self.connect() as db:
            return (db.execute("PRAGMA application_id").fetchone()[0], db.execute("PRAGMA user_version").fetchone()[0]) == (
                APPLICATION_ID, SCHEMA)

    def audit(self, apply, *, initialize=None, prefix_revisions=None):
        with self.connect() as db:
            db.execute("BEGIN")
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise RuntimeError("Ledger integrity check failed.")
            details, fingerprints = {}, {}
            for name, original, revision, materialized in db.execute("SELECT name, original, revision, state FROM memories"):
                target = None if prefix_revisions is None else prefix_revisions.get(name, revision)
                prefix = (None if target is None or target > revision else
                          sha256(canonical(["rtm/evidence-prefix/1", name, original]).encode() + b"\n"))
                state = json.loads(original)
                if initialize is None:
                    state.update(observations={}, probes={})
                else:
                    state = initialize(state)
                count = 0
                for stored_revision, identity, digest, payload in db.execute(
                    "SELECT revision, event_id, digest, payload FROM events WHERE name=? ORDER BY revision", (name,)
                ):
                    event = json.loads(payload)
                    if (stored_revision != count+1 or event["expected_revision"] != count or event["event_id"] != identity
                            or sha256(payload.encode()).hexdigest() != digest):
                        raise RuntimeError("Event integrity or ordering check failed.")
                    if prefix is not None and stored_revision <= target:
                        prefix.update(bytes.fromhex(digest))
                    apply(state, event, count)
                    state = json.loads(canonical(state))
                    count += 1
                if count != revision or canonical(state) != materialized:
                    raise RuntimeError("Materialized memory does not match the event journal.")
                details[name] = count
                if prefix is not None:
                    fingerprints[name] = {"revision": target, "prefix_sha256": prefix.hexdigest()}
        return details if prefix_revisions is None else (details, fingerprints)

    def backup(self, destination):
        destination = Path(destination).resolve()
        fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        try:
            with self.connect() as db:
                copy = sqlite3.connect(destination)
                try:
                    db.backup(copy)
                    if copy.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                        raise RuntimeError("Backup integrity check failed")
                finally:
                    copy.close()
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
