"""Score only the independent frozen-model tests. Conditional on two fixed fits."""

import json
import lzma
from collections import Counter

from rtm_relay_verify import ROOT, check, compare, digest, stats, truth

METHODS = (
    "learn",
    "fixed",
    "mute",
    "once",
    "uniform",
    "rewire",
    "misbind",
    "shift",
    "estimated",
    "half",
    "blind",
    "known",
)


def score(rep):
    raw = (ROOT / f"hold{rep}.json.xz").read_bytes()
    item = json.loads(lzma.decompress(raw))
    source = (ROOT / f"second{rep}.json.xz").read_bytes()
    assert item["source"] == digest(source) and item["rep"] == rep
    assert item["seed"] == 498501001 + 10000 * (rep - 1)
    earlier = json.loads(lzma.decompress(source))["fresh"]
    e = item["evidence"]
    assert len(item["truth"]) == len(item["task"]) == 2048 and set(item["task"]) == set(
        range(4)
    )
    assert len(e["tags"]) == len(e["audit"]) == len(e["reports"]) == 2048
    assert all(a == b and 0 <= a < 4 for a, b in e["tags"])

    def signatures(data):
        z = data["evidence"]
        return [
            json.dumps(t) for t in zip(z["tags"], z["reports"], z["audit"], strict=True)
        ]

    keys = signatures(item)
    assert len(set(keys)) == len(keys) and not set(keys) & set(signatures(earlier))
    rec = item["records"]
    assert set(rec) == set(METHODS)
    for mode, rows in rec.items():
        for row, table in zip(rows, item["truth"], strict=True):
            check(row, table)
        if mode in ("mute", "misbind"):
            assert all(
                a[:3] + a[4:7] == b[:3] + b[4:7]
                for a, b in zip(rec["learn"], rows, strict=True)
            )
    y = [truth(row) for row in item["truth"]]
    results = {}
    for name, rows in rec.items():
        groups = []
        for t in range(4):
            inds = [j for j, g in enumerate(item["task"]) if g == t]
            groups.append(
                stats([rows[j] for j in inds], [y[j] for j in inds])["fixed"][2]
            )
        results[name] = {
            "summary": stats(rows, y),
            "regime_hits": groups,
            "versus": compare(rec["learn"], rows, y),
            "versus_half": compare(rec["half"], rows, y),
        }
    prediction = (
        results["shift"]["versus_half"]["hits"]["both"]["net"] > 0
        and results["half"]["versus"]["hits"]["both"]["net"] <= 0
    )
    strict = all(
        v["net"] > 0 and v["worst"] > 0
        for name in METHODS
        if name not in ("learn", "known", "half")
        for v in results[name]["versus"]["hits"].values()
    )
    return {
        "seed": item["seed"],
        "sha256": digest(raw),
        "checkpoint": item["source"],
        "prediction": prediction,
        "strict_without_privileged": strict,
        "n": len(y),
        "sizes": dict(Counter(item["task"])),
        "methods": results,
    }


if __name__ == "__main__":
    print(json.dumps({rep: score(rep) for rep in (1, 2)}, sort_keys=True, indent=2))
