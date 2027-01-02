"""Timeline of sampled public Westermo test records. See docs/nightly-history.md."""

import hashlib
import heapq
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from night_history import History

HASH = "7025cc28601fe9aa02095314a297e53059df5bcd9d331749d456b990d8976dd2"
HEADER = [
    "jid",
    "system",
    "sessiontype",
    "rel",
    "sstarted",
    "sduration",
    "fgstate",
    "oid",
    "tid",
    "path",
    "parameters",
    "result",
    "ostarted",
    "oduration",
]
DAY = 86400
ORIGIN = datetime.fromisoformat("1970-02-01")  # Obfuscated local times have no zone.
BOUNDARY = 230 * DAY
LATE = 370 * DAY


@dataclass
class Session:
    sid: str
    start: int
    end: int | None
    rows: list = field(default_factory=list)


def seconds(raw):
    return int((datetime.fromisoformat(raw.decode()) - ORIGIN).total_seconds())


def span(stamp, duration):
    if not duration.isdigit() or stamp in (b"", b"NULL", b"\\N"):
        return None
    return seconds(stamp) + int(duration)


def load_sessions(path, tag):
    with Path(path).open("rb") as fh:
        assert hashlib.file_digest(fh, "sha256").hexdigest() == HASH
    with zipfile.ZipFile(path) as archive, archive.open("test-results.csv") as f:
        assert f.readline().decode().split() == HEADER
        return parse_rows(f, tag)


def parse_rows(lines, tag):
    subset = {"a": 0, "b": 1}[tag]
    sessions = {}
    keys = {}
    stats = Counter()
    ids = set()
    for line in lines:
        stats["total"] += 1
        (
            jid,
            system,
            kind,
            rel,
            start,
            duration,
            fg,
            oid,
            tid,
            _,
            params,
            label,
            ostart,
            oduration,
        ) = line.rstrip(b"\r\n").split(b"\t")
        if kind != b"N":
            continue
        stats["nightly"] += 1
        sid = keys.setdefault((jid, system), None)
        if sid is None:
            sid = hashlib.sha256(jid + b"\x00" + system).digest()
            keys[(jid, system)] = sid
        if sid[0] // 16 != subset:
            continue
        stats["chosen"] += 1
        assert oid not in ids
        ids.add(oid)
        if sid not in sessions:
            sessions[sid] = Session(sid.hex(), seconds(start), span(start, duration))
        s = sessions[sid]
        assert s.start == seconds(start)
        end = span(ostart, oduration)
        if s.end is not None and end is not None:
            s.end = max(s.end, end)
        if span(start, duration) is None:
            s.end = None
        order = hashlib.sha256(sid + b"\x00" + oid).digest()[:12]
        y = int(label) if label in (b"0", b"1", b"2", b"3") else -1
        args = ((tid, params), system, rel, fg)
        s.rows.append((order, args, y, end))
    for s in sessions.values():
        s.rows.sort(key=lambda r: r[0])
        assert len({r[0] for r in s.rows}) == len(s.rows)
        if s.end is None:
            stats["missing_end"] += 1
    stats["sessions"] = len(sessions)
    return sorted(sessions.values(), key=lambda s: (s.start, s.sid)), dict(stats)


def timeline(sessions):
    h = History()
    pending = []
    for s in sessions:
        while pending and pending[0][0] < s.start:
            end, _, done = heapq.heappop(pending)
            for _, keys, y, _ in sorted(
                done.rows, key=lambda r: (r[3] if r[3] is not None else end, r[0])
            ):
                if y in (0, 1):
                    h.add(end // DAY, *keys, y)
        day = s.start // DAY
        if s.start >= BOUNDARY or (s.end is not None and s.end < BOUNDARY):
            features = []
            context = []
            label = []
            for _, keys, y, _ in s.rows:
                features.append(h.features(day, *keys))
                context.append((h.status(day, *keys), h.last(day, *keys)))
                label.append(y)
            yield s, np.asarray(features), context, np.asarray(label)
        if s.end is not None:
            assert s.end >= s.start
            heapq.heappush(pending, (s.end, s.sid, s))
