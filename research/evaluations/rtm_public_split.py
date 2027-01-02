"""Label-free inventory of tool reuse in the pinned non-live BFCL Multiple set."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from math import comb, fsum

BLOB = "83643fa853e7a29a50e7303b0279284c37dd63c8"
REF = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"


def normalize(value):
    if isinstance(value, str):
        return " ".join(value.lower().split())
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    return value


def key(value):
    return json.dumps(normalize(value), sort_keys=True, ensure_ascii=False)


def components(index, n):
    neighbors = [set() for i in range(n)]
    for ids in index.values():
        for i in ids:
            neighbors[i].update(ids - {i})
    unseen = set(range(n))
    groups = []
    while unseen:
        stack = [min(unseen)]
        group = set()
        while stack:
            i = stack.pop()
            if i in unseen:
                unseen.remove(i)
                group.add(i)
                stack.extend(neighbors[i])
        groups.append(group)
    groups.sort(key=lambda g: (-len(g), min(g)))
    return groups, neighbors


def crossing(index, left):
    return sum(bool(rows & left and rows - left) for rows in index.values())


def expected(n, k, test):
    if not (0 < test < n and 0 <= k < n):
        raise ValueError()
    return (test / n) * (
        1 - (comb(n - 1 - k, test - 1 - k) / comb(n - 1, test - 1) if k < test else 0.0)
    )


def inventory(rows):
    n = len(rows)
    if n < 2 or n % 2:
        raise ValueError("expected an even number of questions")
    names, schemas, questions = (defaultdict(set) for _ in range(3))
    sizes = Counter()
    for i, r in enumerate(rows):
        fs = r["function"]
        if not 2 <= len(fs) <= 4:
            raise ValueError("candidate count")
        sizes[len(fs)] += 1
        questions["q", key(r["question"])].add(i)
        for f in fs:
            name = normalize(f["name"])
            if not name or i in names["n", name]:
                raise ValueError("empty or duplicate name")
            names["n", name].add(i)
            schemas["s", key([f["description"], f["parameters"]])].add(i)
    ng, adj = components(names, n)
    combined, _ = components({**names, **schemas, **questions}, n)
    left = combined[0]
    duplicate_counts = {
        "name": crossing(names, left),
        "schema": crossing(schemas, left),
        "question": crossing(questions, left),
    }
    assert not any(duplicate_counts.values())
    return {
        "n": n,
        "counts": sizes,
        "choices": sum(k * v for k, v in sizes.items()),
        "names": len(names),
        "name_shared": sum(bool(a) for a in adj),
        "by_name": len(ng),
        "name_largest": len(ng[0]),
        "expected_test_overlap": fsum(expected(n, len(a), n // 2) for a in adj),
        "schema_unique": len(schemas),
        "question_unique": len(questions),
        "combined": len(combined),
        "largest_vs_rest": [len(left), n - len(left)],
        "crossing": duplicate_counts,
        "sizes": sorted((len(g) for g in combined), reverse=True),
        "rows_largest": sorted(i + 1 for i in left),
    }


def scan(raw):
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if blob != BLOB:
        raise ValueError("input blob differs")
    rows = [json.loads(s) for s in raw.splitlines()]
    inv = inventory(rows)
    assert (inv["n"], inv["name_shared"], inv["by_name"], inv["name_largest"]) == (
        200,
        109,
        97,
        95,
    )
    return {
        "revision": REF,
        "blob": blob,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "inventory": inv,
    }


if __name__ == "__main__":
    print(json.dumps(scan(sys.stdin.buffer.read()), indent=2, sort_keys=True))
