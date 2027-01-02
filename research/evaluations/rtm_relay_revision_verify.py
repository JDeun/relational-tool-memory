"""Score the supplement and distribution-shift tests without PyTorch or NumPy."""

import json
import lzma
from collections import Counter

from rtm_relay_verify import ROOT, check, compare, digest, fingerprint, stats, truth

METHODS = (
    "once",
    "direct",
    "shift",
    "fixed",
    "learn",
    "mute",
    "misbind",
    "uniform",
    "rewire",
    "erase",
    "vote",
    "blend",
)


def verify(d, methods):
    logs = d["restoration"]
    old, clean = d["records"]
    assert len(logs) == 4 and logs[:2] == logs[2:]
    assert len(d["truth"]) == 1024 and Counter(d["task"]) == {k: 256 for k in range(4)}
    assert all(a == b and 0 <= a < 4 for a, b in d["evidence"]["tags"])
    assert set(d["damage"]) == set(range(6)) and len(d["damage"]) == 1024
    assert all(state["steps"] == 480 for state in d["fit"].values())
    for ix, record in enumerate((old, clean)):
        assert set(record) == set(methods)
        for name, rows in record.items():
            assert fingerprint(rows) == logs[ix]["actions"][name]
            for row, table in zip(rows, d["truth"], strict=True):
                check(row, table)
            assert fingerprint(rows[ix::2]) == d["locality"][name][ix]
        if "learn" in record:
            # The write is the only difference here. Even the observed action must match.
            for key in ("misbind", "mute"):
                assert all(
                    a[:3] + a[4:7] == b[:3] + b[4:7]
                    for a, b in zip(record["learn"], record[key], strict=True)
                )
            assert all(
                a[:2] + a[4:6] == b[:2] + b[4:6]
                for a, b in zip(record["shift"], record["blend"], strict=True)
            )
            assert logs[ix]["states"]["learn"][0] == logs[ix]["states"]["mute"][0]
    if "learn" in clean:
        assert old["vote"] == clean["vote"]
        assert logs[0]["states"]["learn"] != logs[1]["states"]["learn"]


def collect(d, reference, methods, regimes):
    old, clean = d["records"]
    idx = [k for k, x in enumerate(d["task"]) if x in regimes]
    targets = [truth(d["truth"][i]) for i in idx]
    ref = [reference[i] for i in idx]
    out = {}
    for m in methods:
        good = [clean[m][i] for i in idx]
        bad = [old[m][i] for i in idx]
        out[m] = {
            "clean": stats(good, targets),
            "damaged": stats(bad, targets),
            "repair": compare(good, bad, targets),
            "versus": compare(ref, good, targets),
        }
    return out


def score(rep):
    raw = (ROOT / f"second{rep}.json.xz").read_bytes()
    past = json.loads(lzma.decompress((ROOT / f"repeat{rep}.json.xz").read_bytes()))
    doc = json.loads(lzma.decompress(raw))
    assert doc["rep"] == rep and doc["seeds"] == [
        498301001 + 10000 * (rep - 1) + k * 100 for k in range(5)
    ]
    earlier = doc["supplement"]
    now = doc["fresh"]
    verify(earlier, ["once"])
    verify(now, METHODS)
    for key in ("truth", "damage", "evidence", "task"):
        assert earlier[key] == past[key] and now[key] != past[key]
    assert earlier["probes"] is None
    a, b = now["probes"]
    assert (
        len(a) == len(b) == 6144 and set(a) == set(range(6)) and set(b) == set(range(4))
    )
    reference = past["records"][1]["recurrent"]
    extra = collect(earlier, reference, ["once"], range(4))
    ref = now["records"][1]["learn"]
    groups = {
        name: collect(now, ref, METHODS, ids)
        for name, ids in (
            ("stable", [0]),
            ("A", [1]),
            ("B", [2]),
            ("both", [3]),
            ("novel", [1, 2]),
            ("all", range(4)),
        )
    }
    strict = all(
        v["net"] > 0 and v["worst"] > 0
        for m in METHODS
        if m != "learn"
        for v in groups["all"][m]["versus"]["hits"].values()
    )
    prediction = (
        groups["novel"]["mute"]["versus"]["hits"]["both"]["net"] > 0
        and groups["stable"]["mute"]["versus"]["hits"]["both"]["net"] >= 0
    )
    return {
        "sha256": digest(raw),
        "supplement": extra["once"],
        "groups": groups,
        "restored": True,
        "matched_reads": True,
        "passed": strict,
        "prediction": prediction,
        "parameter_counts": {k: m["parameters"] for k, m in now["fit"].items()},
        "training_actions": dict(Counter(a)),
    }


if __name__ == "__main__":
    print(json.dumps({rep: score(rep) for rep in (1, 2)}, sort_keys=True, indent=2))
