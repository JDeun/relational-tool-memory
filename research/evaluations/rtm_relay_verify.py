"""Pure standard-library independent checks of public episode traces and costs."""

import hashlib
import json
import lzma
import struct
from collections import Counter
from pathlib import Path

ROOT = Path("research/results/rtm-relay-500")
METHODS = ("direct", "recurrent", "flat", "uniform", "rewire", "erase", "vote", "blend")
REGIMES = ("ordinary", "split", "copy", "drift")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def fingerprint(rows):
    return digest(b"".join(struct.pack("<8q", *row) for row in rows))


def truth(row):
    assert len(row) == 6 and all(0 <= x < 4 for x in row)
    return row[2 + row[0]], row[2 + row[1]]


def hits(pred, y):
    assert 0 <= pred < 16
    left, right = divmod(pred, 4)
    return (left == y[0], right == y[1], (left, right) == y)


def check(row, table):
    assert len(row) == 8
    for i in (0, 4):
        probe, observed, pre, post = row[i : i + 4]
        assert 0 <= pre < 16 and 0 <= post < 16
        if probe == -1:
            assert i == 4 and observed == -1 and pre == post
        else:
            assert 0 <= probe < 6 and table[probe] == observed
    assert row[2] == row[6]
    if row[4] != -1:
        assert row[:4] == row[4:]


def delta(left, right):
    assert len(left) == len(right) > 0
    changes = [int(a) - int(b) for a, b in zip(left, right, strict=True)]
    return {
        "gain": changes.count(1),
        "loss": changes.count(-1),
        "net": sum(changes),
        "worst": sum(changes) - max(changes),
    }


def paired(rows, others, targets, index=3):
    left = [hits(row[index], y) for row, y in zip(rows, targets, strict=True)]
    right = [hits(row[index], y) for row, y in zip(others, targets, strict=True)]
    return {
        name: delta([item[i] for item in left], [item[i] for item in right])
        for i, name in enumerate(("a", "b", "both"))
    }


def stats(rows, targets):
    counts = {}
    for k, i in [("pre", 2), ("fixed", 3), ("optional", 7)]:
        groups = [hits(row[i], y) for row, y in zip(rows, targets, strict=True)]
        counts[k] = [sum(col) for col in zip(*groups, strict=True)]
    interventions = delta(
        [hits(row[3], y)[2] for row, y in zip(rows, targets, strict=True)],
        [hits(row[2], y)[2] for row, y in zip(rows, targets, strict=True)],
    )
    asked = sum(row[4] >= 0 for row in rows)
    return dict(
        n=len(rows),
        **counts,
        ask=asked,
        a_probes=sum(row[0] < 2 for row in rows),
        fixes=interventions["gain"],
        losses=interventions["loss"],
        utility=(100 * counts["optional"][2] - 8 * asked) / (100 * len(rows)),
    )


def compare(rows, other, y):
    return {
        "hits": paired(rows, other, y),
        "action_diff": sum(a[0] != b[0] for a, b in zip(rows, other, strict=True)),
        "answer_diff": sum(a[3] != b[3] for a, b in zip(rows, other, strict=True)),
        "skip_diff": sum(
            (a[4] < 0) != (b[4] < 0) for a, b in zip(rows, other, strict=True)
        ),
    }


def gather(correct, old, targets):
    out = {}
    for mode in METHODS:
        rows = correct[mode]
        out[mode] = {
            "clean": stats(rows, targets),
            "damaged": stats(old[mode], targets),
            "repair": compare(rows, old[mode], targets),
            "versus": compare(correct["recurrent"], rows, targets),
        }
    return out


def passes(scores):
    return all(
        v["net"] > 0 and v["worst"] > 0
        for k in METHODS
        if k != "recurrent"
        for v in scores[k]["versus"]["hits"].values()
    )


def score(rep):
    path = ROOT / f"repeat{rep}.json.xz"
    data = path.read_bytes()
    d = json.loads(lzma.decompress(data))
    assert d["rep"] == rep and d["seeds"] == [
        498101001 + 10000 * (rep - 1) + k * 100 for k in range(4)
    ]
    clean, old = d["records"][1], d["records"][0]
    n = len(d["truth"])
    assert n == 1024 and Counter(d["task"]) == {i: 256 for i in range(4)}
    assert len(d["damage"]) == n and set(d["damage"]) == set(range(6))
    y = list(map(truth, d["truth"]))
    e = d["evidence"]
    assert set(e) == {"tags", "reports", "audit"}
    assert all(len(field) == n for field in e.values())
    assert all(a == b and 0 <= a < 4 for a, b in e["tags"])
    assert all(
        len(rows) == 6
        and all(len(row) == 3 and all(0 <= v < 4 for v in row) for row in rows)
        for rows in e["reports"]
    )
    assert all(
        len(rows) == 2 and all(len(row) == 3 and set(row) <= {0, 1} for row in rows)
        for rows in e["audit"]
    )
    replay = d["restoration"]
    assert len(replay) == 4 and replay[:2] == replay[2:]
    assert replay[0]["states"]["recurrent"] != replay[1]["states"]["recurrent"]
    for stage, record in enumerate((old, clean)):
        assert set(record) == set(METHODS)
        for mode, rows in record.items():
            assert fingerprint(rows) == replay[stage]["actions"][mode]
            for row, table in zip(rows, d["truth"], strict=True):
                check(row, table)
        for one, two in zip(record["blend"], record["direct"], strict=True):
            assert one[:2] == two[:2] and one[4:6] == two[4:6]
    assert old["vote"] == clean["vote"]
    for mode in METHODS:
        a, b, c, f = d["locality"][mode]
        assert a == b == fingerprint(old[mode][::2]) and c == f == fingerprint(
            clean[mode][1::2]
        )
    all_scores = gather(clean, old, y)
    groups = {}
    for k, regime in enumerate(REGIMES):
        ix = [i for i, s in enumerate(d["task"]) if s == k]
        groups[regime] = gather(
            *[{m: [rec[m][i] for i in ix] for m in METHODS} for rec in (clean, old)],
            [y[i] for i in ix],
        )
    assert all(
        sum(g[mode]["clean"]["fixed"][2] for g in groups.values())
        == all_scores[mode]["clean"]["fixed"][2]
        for mode in METHODS
    )
    assert all(info["steps"] == 480 for info in d["fit"].values())
    return {
        "sha256": digest(data),
        "versions": d["versions"],
        "seeds": d["seeds"],
        "n": n,
        "restored": True,
        "unrelated_preserved": True,
        "passed": passes(all_scores),
        "scores": all_scores,
        "regimes": groups,
        "parameters": {k: v["parameters"] for k, v in d["fit"].items()},
        "same_bridge": sum(t[0] == t[1] for t in d["truth"]),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {k: score(k) for k in (1, 2)}, indent=2, sort_keys=True, allow_nan=False
        )
    )
