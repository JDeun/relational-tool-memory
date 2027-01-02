"""Additional paired checks on public Westermo records. No fitting or reranking."""

import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from night_timeline import BOUNDARY, DAY, HASH, seconds, span


def digest(raw):
    return hashlib.sha256(raw).digest()


def cohort(path, t):
    # One cohort at a time to avoid retaining the uncompressed dataset.
    keys = {}
    end = {}
    events = []
    with zipfile.ZipFile(path) as archive, archive.open("test-results.csv") as f:
        next(f)
        for buf in f:
            jid, sysname, typ, rest = buf.rstrip(b"\n\r").split(b"\t", 3)
            if typ != b"N":
                continue
            key = (jid, sysname)
            if key not in keys:
                keys[key] = digest(jid + b"\0" + sysname)
            sid = keys[key]
            if sid[0] // 16 != t:
                continue
            rel, ss, sd, fg, oid, tid, _, params, y, ts, td = rest.split(b"\t")
            finish = span(ss, sd)
            close = span(ts, td)
            if sid not in end:
                end[sid] = finish
            if end[sid] is None or finish is None:
                end[sid] = None
            elif close is not None:
                end[sid] = max(end[sid], close)
            if y not in (b"0", b"1"):
                continue
            rank = digest(sid + b"\0" + oid)[:12]
            identity = (tid, params, sysname, rel)
            events.append((seconds(ss), sid, rank, identity, fg, int(y), close))
    known = [
        (end[sid], sid, ts if ts is not None else end[sid], rank, identity, fg, y)
        for _, sid, rank, identity, fg, y, ts in events
        if end[sid] is not None
    ]
    known.sort()
    offset = 0
    latest = {}
    counts = Counter()
    histories = defaultdict(list)
    for start, sid, rank, identity, fg, y, _ in sorted(events):
        if start < BOUNDARY:
            continue
        while offset < len(known) and known[offset][0] < start:
            _, _, _, _, id0, state, label = known[offset]
            latest[id0] = (state, label)
            offset += 1
        if identity not in latest:
            counts["new"] += 1
            continue
        prev, val = latest[identity]
        changed = int(prev != fg)
        counts[f"{val}-{changed}"] += 1
        counts[f"{val}-{changed}-fail"] += y
        histories[identity, val].append([start, sid[:8].hex(), rank.hex(), changed, y])
    records = []
    for (identity, val), items in histories.items():
        if len({x[3] for x in items}) != 2:
            continue
        a = [i for i, x in enumerate(items) if x[3] == 0]
        b = [i for i, x in enumerate(items) if x[3] == 1]
        # Items are in immutable chronological and identifier order.
        dist, i, j = min((abs(items[i][0] - items[j][0]), i, j) for i in a for j in b)
        matched = [i, j] if dist <= 28 * DAY else []
        records.append([digest(b"\0".join(identity))[:12].hex(), val, items, matched])
    return {"counts": dict(counts), "records": records}


def main(path):
    with Path(path).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == HASH
    cases = {tag: cohort(path, t) for t, tag in enumerate("abcdef")}
    print(
        json.dumps(
            {
                "source": "Per Erik Strandberg, Westermo test results v1.0 CC BY 4.0, sampled and matched, see docs/nightly-history.md",
                "data": cases,
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
