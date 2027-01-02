"""Rebuild unseen-candidate labels and alert counts without the model or scorer."""

import base64
import binascii
import json
import re
import struct
import sys
from pathlib import Path

_UUID = re.compile(r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}", re.IGNORECASE)


def _require(ok, field):
    if not ok:
        raise ValueError(f"invalid archive {field}")


def _unique(items):
    data = dict(items)
    _require(len(data) == len(items), "duplicate field")
    return data


def _ranks(encoded, count, bank):
    _require(
        type(encoded) is str and len(encoded) == 4 * ((2 * count + 2) // 3),
        "rank string",
    )
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid rank encoding") from exc
    _require(
        len(raw) == 2 * count and base64.b64encode(raw).decode() == encoded, "rank size"
    )
    groups = {val for (val,) in struct.iter_unpack("<H", raw)}
    _require(not groups or max(groups) == len(groups) - 1, "dense rank groups")
    if bank:
        _require(groups <= {0}, "bank ties")


def _frames(series, vocab):
    # Discover each dependency's very first version independently. Equal-version
    # arrivals all see the same candidates, including any other true arrivals.
    first = {}
    for t, frame in enumerate(series):
        for dep in frame:
            first.setdefault(dep, t)
    starts = {}
    for dep, t in first.items():
        if t:
            starts.setdefault(t - 1, set()).add(dep)
    for t, fresh in sorted(starts.items()):
        candidates = [uid for uid in vocab if first.get(uid, len(series)) > t]
        yield (
            t,
            len(fresh),
            [i for i, d in enumerate(candidates) if d in fresh],
            len(candidates),
        )


def _project(record, series, vocab, methods):
    ticks = len(series) - 1
    _require(
        isinstance(record, dict)
        and type(record.get("ticks")) is int
        and record["ticks"] == ticks,
        "ticks",
    )
    events = record.get("events")
    expected = list(_frames(series, vocab))
    _require(type(events) is list and len(events) == len(expected), "events")
    times = set()
    known = unseen = mixed = oov_only = arrays = 0
    for event, (t, count, targets, size) in zip(events, expected, strict=True):
        _require(isinstance(event, dict), "event")
        for k, want in (("t", t), ("n", count)):
            _require(type(event.get(k)) is int and event[k] == want, k)
        pos = event.get("pos")
        _require(
            type(pos) is list and all(type(v) is int for v in pos) and pos == targets,
            "labels",
        )
        scores = event.get("ranks")
        _require(type(scores) is dict and scores.keys() == methods, "rank methods")
        for name, value in scores.items():
            _ranks(value, size, name == "bank")
            arrays += 1
        known += len(targets)
        unseen += count - len(targets)
        oov_only += int(not targets)
        mixed += int(0 < len(targets) < count)
        times.add(t)
    for key in ("alerts", "false", "alarm"):
        _require(type(record.get(key)) is dict and record[key].keys() == methods, key)
    for name, bits in record["alarm"].items():
        _require(
            type(bits) is str and len(bits) == ticks and set(bits) <= set("01"), "bits"
        )
        fired = {i for i, bit in enumerate(bits) if bit == "1"}
        for field, want in (("alerts", len(fired)), ("false", len(fired - times))):
            value = record[field][name]
            _require(type(value) is int and value == want, field)
    return {
        "ticks": ticks,
        "events": len(times),
        "known": known,
        "oov": unseen,
        "mixed": mixed,
        "oov_only": oov_only,
        "rank_arrays": arrays,
        "alarm_bits": ticks * len(methods),
    }


def check(groups, cohort, raw):
    _require(
        cohort in ("A", "B") and isinstance(raw, dict) and raw.get("cohort") == cohort,
        "cohort",
    )
    _require(not _UUID.search(json.dumps(raw, ensure_ascii=False)), "literal UUID")
    train = groups["train" + cohort]
    test = groups["test" + cohort]
    _require(not train.keys() & test.keys(), "project overlap")
    vocab = sorted(
        {uid for history in train.values() for frame in history for uid in frame}
    )
    names = raw.get("methods")
    _require(
        type(names) is list and all(type(k) is str and k for k in names), "methods"
    )
    methods = set(names)
    _require(len(methods) == len(names) and "bank" in methods, "methods")
    records = raw.get("projects")
    _require(type(records) is list and len(records) == len(test) == 24, "project count")
    totals = {}
    for record, series in zip(records, test.values(), strict=True):
        for field, n in _project(record, series, vocab, methods).items():
            totals[field] = totals.get(field, 0) + n
    return dict(projects=len(records), methods=len(methods), **totals)


def verify(root, a, b):
    from rtm_lib_source import projects

    groups, _ = projects(root)
    result = {}
    methods = None
    for cohort, path in (("A", a), ("B", b)):
        raw = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique)
        result[cohort] = check(groups, cohort, raw)
        if methods is not None:
            _require(methods == set(raw["methods"]), "method drift")
        methods = set(raw["methods"])
    return {"passed": True, "checks": result}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("expected root and two raw trial files")
    print(json.dumps(verify(*sys.argv[1:]), sort_keys=True))
