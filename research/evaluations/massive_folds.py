"""Disjoint development and evaluation families for the bilingual transfer audit."""

import hashlib
import json
import sys
import unicodedata
from dataclasses import dataclass

from massive_source import LANGS, files

FOLDS = {
    "dev": ["email", "audio", "music", "play", "general", "weather"],
    "A": ["alarm", "calendar", "datetime", "transport", "lists"],
    "B": ["cooking", "iot", "news", "qa", "recommendation", "social", "takeaway"],
}
SPLIT = {v: k for k, vs in FOLDS.items() for v in vs}
assert len(SPLIT) == 18


@dataclass(frozen=True)
class Query:
    text: str
    lang: str


@dataclass(frozen=True)
class Record:
    source: int
    query: Query
    name: str
    args: dict

    @property
    def fold(self):
        return SPLIT[self.name.partition(".")[0]]


def normalize(s):
    return "".join(
        c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum()
    )


def grams(s):
    return {s[i : i + 3] for i in range(len(s) - 2)}


def group(rows, exposed):
    parent = list(range(len(rows)))

    def root(j):
        while j != parent[j]:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    normalized = [normalize(row.query.text) for row in rows]
    tokens = [grams(s) for s in normalized]
    for i, r in enumerate(rows):
        assert normalized[i]
        for j in range(i):
            n = len(tokens[i]) + len(tokens[j])
            if (
                r.source == rows[j].source
                or normalized[i] == normalized[j]
                or (n and 20 * len(tokens[i] & tokens[j]) >= 9 * n)
            ):
                parent[root(i)] = root(j)
    groups = {}
    for j, row in enumerate(rows):
        groups.setdefault(root(j), []).append(row)
    keep = []
    removed = {"exposed": 0, "cross": 0, "within": 0}
    for bucket in groups.values():
        if any(r.source in exposed for r in bucket):
            removed["exposed"] += len(bucket)
        elif len({r.fold for r in bucket}) > 1:
            removed["cross"] += len(bucket)
        else:
            by_lang = {}
            for row in sorted(bucket, key=lambda r: r.source, reverse=True):
                by_lang[row.query.lang] = row
            keep.extend(by_lang.values())
            removed["within"] += len(bucket) - len(by_lang)
    assert len(keep) + sum(removed.values()) == len(rows)
    return keep, removed


def order(r):
    return hashlib.sha256((r.query.lang + "\n" + r.query.text).encode()).digest()


def dataset(root):
    all_files = {}
    hashes = {}
    for lang, kind, sha, rows in files(root):
        all_files[lang, kind] = rows
        hashes[lang + "/" + kind] = sha
    functions = all_files[LANGS[0], "input.jsonl"][0]["function"]
    schema = {f["name"]: f for f in functions}
    assert len(schema) == len(functions) == 55
    records = []
    seen = {}
    exposed = set()
    for lang, count in zip(LANGS, (192, 190), strict=True):
        requests = all_files[lang, "input.jsonl"]
        answers = all_files[lang, "golden.jsonl"]
        assert len(requests) == len(answers) == count
        exposed.add(int(requests[0]["id"]))
        assert len({int(r["id"]) for r in requests}) == count
        for r, gold in zip(requests, answers, strict=True):
            assert r["function"] == functions and r["gt"] == gold
            sid = int(r["id"])
            ((name, args),) = gold.items()
            assert seen.setdefault(sid, name) == name
            p = schema[name]["parameters"]
            assert set(args) == set(p["properties"])
            assert all(v and all(isinstance(x, str) for x in v) for v in args.values())
            assert all("" not in args[key] for key in p["required"])
            records.append(Record(sid, Query(r["question"], lang), name, args))
    assert len(records) - len(seen) == 32
    keep, removed = group(records, exposed)
    folds = {k: sorted([r for r in keep if r.fold == k], key=order) for k in FOLDS}
    assert set(SPLIT) == {f.partition(".")[0] for f in schema}
    assert all(len({r.fold for r in keep if r.source == i}) <= 1 for i in seen)
    report = {"source_sha256": hashes, "removed": removed, "groups": {}}
    for fold, items in folds.items():
        meta = {
            "rows": len(items),
            "sources": len({r.source for r in items}),
            "functions": len({r.name for r in items}),
            "input_digest": hashlib.sha256(
                b"".join(order(r) for r in items)
            ).hexdigest(),
        }
        for l in LANGS:
            meta[l] = sum(r.query.lang == l for r in items)
            assert meta[l]
        report["groups"][fold] = meta
    return dict(sorted(schema.items())), folds, report


def matches(name, args, r):
    if name != r.name or not isinstance(args, dict) or not args.keys() <= r.args.keys():
        return False
    return all(
        isinstance(args.get(k, ""), str) and args.get(k, "") in allowed
        for k, allowed in r.args.items()
    )


if __name__ == "__main__":
    print(json.dumps(dataset(sys.argv[1])[2], sort_keys=True, indent=2))
