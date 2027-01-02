"""Audit a sealed SGD run without Transformers or Qwen3 weights.

The auditor independently builds candidate strings and their message offsets.
Public annotations are used here only after the pointer indices are frozen.
"""

import hashlib
import json
import lzma
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sgd_control import controls
from sgd_source import clean, dataset, read, sample, schemas

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-sgd-489"
PINS = {
    "06": "2e071d699b91c1a503fa1dacc745aef3ec003067ed6797afa18dfd35e396147b",
    "17": "382f5f990be175333e9a9452946c090b4fbfa556beb6807f60a43d90915466b9",
}
WEIGHTS = {
    "06": "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa",
    "17": "3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6",
}
METHODS = ("full", "inside", "reverse", "local", "external", "bare", "latest")
ORDER = ("dev", "dev_v5", "test", "test_v5", "control")


def unique(pairs):
    row = dict(pairs)
    assert len(row) == len(pairs)
    return row


def load_run(tag, sampling):
    packed = (ROOT / (tag + ".json.xz")).read_bytes()
    assert hashlib.sha256(packed).hexdigest() == PINS[tag]
    raw = json.loads(lzma.decompress(packed), object_pairs_hook=unique)
    assert raw["model"] == WEIGHTS[tag] and raw["tag"] == tag
    assert (
        raw["sample"]
        == hashlib.sha256(json.dumps(sampling, sort_keys=True).encode()).hexdigest()
    )
    p = raw["proof"]
    assert set(p["weights"]) == {"bare", "full"}
    for w in p["weights"].values():
        assert len(w) == 36 and np.isfinite(w).all()
    assert all(p["weights"]["bare"][j] == 0 for j in [23, 24, 28, 29, 33, 34])
    assert p["training_words"] > 0 and len(set(p["features"].values())) == 6
    assert len(p["branch_change"]) == 88 and all(
        0 <= m <= n for n, m in p["branch_change"]
    )
    assert set(raw["predictions"]) == set(METHODS)
    assert all(len(m) == 56 for m in raw["predictions"].values())
    return raw


@dataclass
class Row:
    turn: int
    slot: int
    cat: bool
    options: list
    expected: frozenset
    event: str
    locations: set


def options(dialogue, target, original=None):
    # Each candidate stores text, message and half-open character interval.
    pool = []
    prior = [frozenset() for _ in dialogue.fields]
    turn = 0
    for t, (speaker, text) in enumerate(dialogue.turns):
        tokens = list(re.finditer(r"\w+(?:[.’'/:\-]\w+)*", text))
        for i, left in enumerate(tokens):
            for right in tokens[i : i + 5]:
                lo, hi = left.start(), right.end()
                pool.append((clean(text[lo:hi]), (t, lo, hi)))
        if speaker != "USER":
            continue
        if original:
            source, spec = original
            msg = source["turns"][t]
            assert msg["utterance"] == text
            (frame,) = msg["frames"]
            annotations = frame["slots"]
        for j, s in enumerate(dialogue.fields):
            y = target[turn][j]
            if original:
                k = spec["slots"][j]["name"]
                assert y == {clean(v) for v in frame["state"]["slot_values"].get(k, [])}
            if not y:
                event = "removed" if prior[j] else "inactive"
            elif not prior[j]:
                event = "new"
            else:
                event = "kept" if not y.isdisjoint(prior[j]) else "replaced"
            prior[j] = y
            default = [("", None), ("dontcare", None)] + [
                (clean(c), None) for c in s.choices
            ]
            locations = set()
            if original and y and not s.categorical:
                for a in annotations:
                    if a["slot"] == k:
                        start, end = a["start"], a["exclusive_end"]
                        if clean(text[start:end]) in y:
                            locations.add((t, start, end))
            yield Row(t, j, s.categorical, default + pool, y, event, locations)
        turn += 1
    assert turn == len(target)


def assess(rows, predictions, seen):
    expected = Counter()
    totals = {k: Counter() for k in METHODS}
    bits = {k: [] for k in METHODS}
    all_hits = {k: [] for k in METHODS}
    values = {k: [] for k in METHODS}
    forced = {}
    new_prediction = {}
    for seq, (r, idx) in enumerate(
        zip(rows, zip(*(predictions[k] for k in METHODS), strict=True), strict=True)
    ):
        active = bool(r.expected)
        valid = r.expected or {""}
        key = r.turn
        recoverable = any(x in valid for x, _ in r.options)
        forced[key] = forced.get(key, True) and recoverable
        groups = ["total", r.event]
        if active:
            groups += ["active", "cat" if r.cat else "noncat"]
        if active and r.expected.isdisjoint(seen):
            groups.append("unseen")
        if r.locations:
            groups.append("grounded")
        expected.update(groups)
        if recoverable and active:
            expected["candidate_hit"] += 1
        if r.locations and any(pos in r.locations for _, pos in r.options):
            expected["position_hit"] += 1
        got = {}
        for k, i in zip(METHODS, idx, strict=True):
            assert type(i) is int and 0 <= i < len(r.options)
            value, pos = r.options[i]
            if k == "latest" and pos is not None:
                assert pos[0] == r.turn
            ok = value in valid
            got[k] = ok
            if ok:
                totals[k].update(groups)
            if not active and value:
                totals[k]["spurious"] += 1
            if r.locations and pos in r.locations:
                totals[k]["position"] += 1
            bits[k].append(ok)
            values[k].append(value)
            new_prediction[k, key] = new_prediction.get((k, key), True) and ok
        for k in METHODS:
            totals[k]["gain"] += int(got["inside"] and not got[k])
            totals[k]["loss"] += int(got[k] and not got["inside"])
            totals[k]["lost_kept"] += int(
                r.event == "kept" and got[k] and not got["inside"]
            )
            totals[k]["different"] += int(values[k][-1] != values["inside"][-1])
    expected.update({"turns": len(forced), "possible_turns": sum(forced.values())})
    for k in METHODS:
        all_hits[k] = [new_prediction[k, key] for key in forced]
        totals[k]["turns"] += sum(all_hits[k])
    return expected, totals, bits, all_hits, values


def restricted_upper(rows, head):
    # An optimistic diagnostic. Allow every span to win or lose at will, but
    # preserve the trained preferences between the non-span candidates.
    ceilings = {}
    result = Counter()
    for r in rows:
        constants = [v for v, p in r.options if p is None]
        spans = {v for v, p in r.options if p is not None}
        assert constants[:2] == ["", "dontcare"]
        # Intercept and categorical flag are identical across all constants.
        scores = [
            head[1],
            head[2],
            *[head[3] + head[7] * int(v in spans) for v in constants[2:]],
        ]
        top = constants[int(np.argmax(scores))]
        good = r.expected or {""}
        possible = not good.isdisjoint(spans) or top in good
        ceilings[r.turn] = ceilings.get(r.turn, True) and possible
        result["active"] += int(possible and bool(r.expected))
        result["inactive"] += int(possible and not r.expected)
        result["newly_blocked"] += int(not possible and not good.isdisjoint(constants))
    result["turns"] = sum(ceilings.values())
    return result


def add_stats(items, source, schema, raw, start, seen):
    upper = Counter()
    total = Counter()
    methods = {k: Counter() for k in METHODS}
    bits = {k: [] for k in METHODS}
    hits = {k: [] for k in METHODS}
    answers = {k: [] for k in METHODS}
    for j, (d, y) in enumerate(items):
        original = None
        if source:
            sample = source[j]
            original = sample, schema[sample["services"][0]]
        predictions = {k: raw["predictions"][k][start + j] for k in METHODS}
        rows = list(options(d, y, original))
        upper.update(restricted_upper(rows, raw["proof"]["weights"]["full"]))
        counts, stats, slots, turns, values = assess(rows, predictions, seen)
        assert counts["total"] == raw["proof"]["branch_change"][32 + start + j][0]
        total.update(counts)
        for k in METHODS:
            methods[k].update(stats[k])
            bits[k].extend(slots[k])
            hits[k].extend(turns[k])
            answers[k].append(values[k])
    for k in ("inside", "full", "reverse", "local", "external"):
        assert methods[k]["active"] <= upper["active"] <= total["candidate_hit"]
        assert methods[k]["turns"] <= upper["turns"] <= total["possible_turns"]
    return (
        {
            "restricted_upper": dict(upper),
            "expected": dict(total),
            "scores": {k: dict(v) for k, v in methods.items()},
        },
        bits,
        hits,
        answers,
    )


def explicit_control(dialogue):
    # An exact interpreter for the invented control grammar only.
    start = end = ""
    seq = []
    for speaker, text in dialogue.turns:
        if speaker != "USER":
            continue
        if text.startswith("Start from "):
            start, end = clean(text[11:-1]).split(" and travel to ")
        elif text.startswith("Change the starting point to "):
            start = clean(text.split()[-1][:-1])
        elif text.startswith("Remove "):
            start = ""
        elif text.startswith("Set the starting point to "):
            start = clean(text.split()[-2])
        else:
            assert text == "Keep my choices."
        seq.extend((start, end))
    return seq


def paired(values):
    # Two histories have different initial sources and identical intervening requests.
    output = {}
    values["explicit"] = [explicit_control(d) for d, _ in controls()]
    for k in (*METHODS, "explicit"):
        seq = values[k]
        assert len(seq) == 8
        expected = [
            tuple(next(iter(x), "") for state in y for x in state)
            for _, y in controls()
        ]
        good = [
            [a == b for a, b in zip(x, y, strict=True)]
            for x, y in zip(seq, expected, strict=True)
        ]
        passes = [
            sum(
                all(good[i][t] and good[i + 1][t] for t in (j, j + 1))
                for i in range(0, 8, 2)
            )
            for j in range(0, 10, 2)
        ]
        output[k] = {
            "pairs": passes,
            "both_paths": sum(all(good[i] + good[i + 1]) for i in range(0, 8, 2)),
            "unrelated_all": sum(all(r[1::2]) for r in good),
            "anchor_steps": [sum(r[j] for r in good) for j in range(0, 10, 2)],
        }
    return output


def flips(x, y):
    assert len(x) == len(y)
    return [
        sum(a and not b for a, b in zip(x, y, strict=True)),
        sum(b and not a for a, b in zip(x, y, strict=True)),
    ]


def report(path):
    data, meta = dataset(path)
    assert meta == json.loads((ROOT / "sampling.json").read_text())
    bag, _ = read(path)
    schema, _ = schemas(bag)
    raw_source, _ = sample(bag, schema)
    assert not set(meta["splits"]["dev"]["picked"]) & set(
        meta["splits"]["test"]["picked"]
    )
    seen = {
        x
        for _, _, targets in data["train"]
        for slots in targets
        for vals in slots
        for x in vals
    }
    summary = {}
    for tag in WEIGHTS:
        raw = load_run(tag, meta)
        p = raw["proof"]
        record = {
            "bindings": p["training_words"],
            "changed": sum(t[1] for t in p["branch_change"][32:80]),
        }
        index = 0
        for split in ("dev", "test"):
            check = meta["splits"][split]["counts"]
            observed = []
            for vi in (0, 1):
                items = [(row[vi], row[2]) for row in data[split]]
                scores, bits, hits, values = add_stats(
                    items, raw_source[split], schema[split], raw, index, seen
                )
                key = split + ("_v5" if vi else "")
                record[key] = scores
                exp = scores["expected"]
                assert (
                    exp["total"] == check["probes"] and exp["turns"] == check["users"]
                )
                for kind in ("inactive", "new", "kept", "replaced", "removed"):
                    assert exp.get(kind, 0) == check.get(kind, 0)
                observed.append((bits, hits, values))
                index += len(items)
            a, b = observed
            record[split + "_flips"] = {
                k: {
                    "slots": flips(a[0][k], b[0][k]),
                    "turns": flips(a[1][k], b[1][k]),
                    "changed_values": sum(
                        u != v
                        for x, y in zip(a[2][k], b[2][k], strict=True)
                        for u, v in zip(x, y, strict=True)
                    ),
                }
                for k in METHODS
            }
        assert index == 48
        scores, _, _, values = add_stats(controls(), None, None, raw, index, seen)
        record["control"] = scores
        record["paired"] = paired(values)
        assert record["paired"]["explicit"]["both_paths"] == 4
        summary[tag] = record
    for split in ORDER:
        assert summary["06"][split]["expected"] == summary["17"][split]["expected"]
    return summary


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
