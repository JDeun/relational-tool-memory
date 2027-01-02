"""Verify live outputs against both independent training runs before summarizing time."""

import hashlib
import json
import lzma
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-route-494"
METHODS = ("inside", "two", "mixture", "three", "external", "single", "one", "entropy")


def quantiles(elapsed):
    return [median(elapsed), sorted(elapsed)[ceil(0.95 * len(elapsed)) - 1]]


def check(batch, m, start):
    for key in ("a", "y", "pair"):
        assert batch[key] == m["own"][key][start : start + 64]
    assert batch["depth"] == m["depth"][start : start + 64]
    assert batch["candidates"] == m["enumerated"][start : start + 64]
    assert len(batch["ns"]) == 5 and min(batch["ns"]) > 0


def stats(record, raw):
    name = record["method"]
    mem = record["rss_bytes"]
    levels = [mem[k] for k in ("base", "ready", "warmed", "served", "final")]
    assert min(levels) > 0 and sorted(levels) == levels
    solved = 0
    blocks = 0
    calls = 0
    times = []
    changes = []
    undo = []
    assert len(record["batches"]) == len(record["updates"]) == 16
    for i, (batch, update) in enumerate(
        zip(record["batches"], record["updates"], strict=True)
    ):
        d = raw["ab"[i // 8]]
        start = (i % 8) * 64
        m = d["models"][name]
        check(batch, m, start)
        if "audit" in m:
            check(update["changed"], m["audit"]["changed"], start)
        else:
            assert (
                len(update["changed"]["a"]) == 64 and min(update["changed"]["ns"]) > 0
            )
        solved += sum(
            a == b
            for a, b in zip(
                batch["pair"], d["answers"][start : start + 64], strict=True
            )
        )
        calls += sum(a >= 0 for a in batch["a"])
        blocks += sum(batch["depth"])
        times.append([x * 1e-6 for x in batch["ns"]])
        changes.append((update["edit_ns"] + sum(update["changed"]["ns"])) * 1e-6)
        undo.append((update["undo_ns"] + sum(update["restore_ns"])) * 1e-6)
    elapsed = [sum(t) for t in times]
    return {
        "correct": solved,
        "calls": calls,
        "block_rows": blocks,
        "total_ms": sum(elapsed),
        "ms_per_correct": sum(elapsed) / solved,
        "batch_median_p95_ms": quantiles(elapsed),
        "stages_ms": [sum(x) for x in zip(*times, strict=True)],
        "edit_ms": sum(changes),
        "undo_ms": sum(undo),
        "serving_mib": mem["served"] / 2**20,
        "rise_mib": (mem["served"] - mem["base"]) / 2**20,
        "with_edits_mib": mem["final"] / 2**20,
    }


def report():
    packed = (ROOT / "timing.json").read_bytes()
    timing = json.loads(packed)
    raw = {
        tag: json.loads(lzma.decompress((ROOT / f"{tag}.json.xz").read_bytes()))
        for tag in "ab"
    }
    results = {name: [] for name in METHODS}
    assert len(timing["rounds"]) == 3
    for records in timing["rounds"]:
        assert sorted(r["method"] for r in records) == sorted(METHODS)
        for record in records:
            results[record["method"]].append(stats(record, raw))
    summary = {}
    for name, rounds in results.items():
        item = {}
        for k in rounds[0]:
            values = [r[k] for r in rounds]
            item[k] = (
                [median(xs) for xs in zip(*values, strict=True)]
                if isinstance(values[0], list)
                else median(values)
            )
        for key in ("correct", "calls", "block_rows"):
            assert all(r[key] == item[key] for r in rounds)
        summary[name] = item
    comparisons = {
        name: {
            metric: sum(
                a[metric] < b[metric]
                for a, b in zip(results["inside"], rounds, strict=True)
            )
            for metric in ("total_ms", "rise_mib", "serving_mib", "with_edits_mib")
        }
        for name, rounds in results.items()
        if name != "inside"
    }
    return {
        "sha256": hashlib.sha256(packed).hexdigest(),
        "median": summary,
        "trials": results,
        "strict_wins_out_of_three": comparisons,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
