"""Independent scorer for sealed, full-head paired logits. Does not load a model."""

import hashlib
import json
import lzma
import math
from pathlib import Path
from statistics import mean, median

from rtm_bridge_bounds import bounds

ROOT = Path("research/results/rtm-bridge-499")
MODES = ("base", "context", "early", "late", "output", "direct", "reversed")
QUERIES = {
    "first": ("first",),
    "two": ("two",),
    "natural": ("natural",),
    "four": ("first", "two"),
    "six": ("first", "two", "natural"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(log, c):
    assert log["id"] == c["id"]
    reports = sorted(c["names"][0])
    assert log["events"] == [
        [op, reports.index(v)]
        for op, v in zip(
            ("read", "change", "undo", "redo"), c["names"][0] * 2, strict=True
        )
    ]
    assert set(log["writes"]) == {"7", "21"}
    for values in log["writes"].values():
        assert (
            len(values) == 4
            and values[0] != values[1]
            and values[:2] == values[2:]
            and all(len(h) == 64 for h in values)
        )
    assert (
        len(log["sites"]) == 24
        and len(log["tokens"]) == 41
        and len(log["replayed"]) == 8
    )
    assert all(0 <= s < log["tokens"][name] - 1 for name, s in log["sites"].items())
    assert set(log["scores"]) == {"first", "two", "natural", "copy"}
    for task, items in log["scores"].items():
        assert set(items) == set(MODES[:5]) | (
            {"direct"} if task in ("two", "natural") else set()
        )
        assert (
            len({s for name, s in log["sites"].items() if name.startswith(task + ".")})
            == 1
        )
        for w in range(2):
            assert all(
                log["tokens"][task + "." + m + str(w)] == log["tokens"][task]
                for m in ("early", "late", "restore")
            )
            assert len(log["replayed"][task + str(w)]) == 2
        for mode, obs in items.items():
            assert len(obs) == (1 if mode == "base" else 2)
            for row in obs:
                a, b, o, m, n, k = row
                assert all(map(math.isfinite, row)) and 0 <= k < 151936
                assert m == max(a, b, o) and n <= m and n >= sorted([a, b, o])[1]
                if task != "copy":
                    tokens = c["heads"][int(task != "first")]
                    if k in tokens:
                        assert row[tokens.index(k)] == m
                    elif n != m:
                        assert o == m and max(a, b) < m
    assert log["scores"]["two"]["direct"] == log["scores"]["natural"]["direct"]


def get(log, task, mode):
    scores = log["scores"][task]
    if mode == "reversed":
        return scores["early"][::-1]
    if mode == "base":
        return scores["base"] * 2
    return scores[mode]


def correct(pair, full=False):
    return [
        row[i] > row[1 - i] and (not full or row[i] > row[2])
        for i, row in enumerate(pair)
    ]


def outcome(log, mode, tasks, full=False):
    return [
        all(bits)
        for bits in zip(
            *(
                [True, True]
                if mode == "direct" and task == "first"
                else correct(get(log, task, mode), full)
                for task in tasks
            ),
            strict=True,
        )
    ]


def summarize(logs, mode, tasks):
    data = [outcome(log, mode, tasks) for log in logs]
    free = [outcome(log, mode, tasks, True) for log in logs]
    pairs = [
        [
            [r[:3] for r in get(log, task, mode)]
            for task in tasks
            if not (mode == "direct" and task == "first")
        ]
        for log in logs
    ]
    v = {
        "old": sum(x for x, _ in data),
        "new": sum(y for _, y in data),
        "both": sum(map(all, data)),
        "top_both": sum(map(all, free)),
        "top_singles": sum(map(sum, free)),
    }
    if pairs[0]:
        for full, name in [(False, "pair_bias"), (True, "top_bias")]:
            counts = bounds(pairs, full=full)
            assert counts["raw"] == v["top_both" if full else "both"]
            assert (
                counts["raw"]
                <= counts["common"]
                <= counts["individual"]
                <= counts["directional"]
                <= len(logs)
            )
            v[name] = counts
        if len(tasks) == 1:
            changes = [(b[1] - b[0]) - (a[1] - a[0]) for [(a, b)] in pairs]
            v["median_shift"] = median(changes)
            v["reverse"] = sum(x < 0 for x in changes)
            v["stationary"] = changes.count(0)
    return v


def contrasts(logs, tasks, alt):
    left = [outcome(log, "early", tasks) for log in logs]
    right = [outcome(log, alt, tasks) for log in logs]
    result = {}
    for key, fn in (("old", lambda x: x[0]), ("new", lambda x: x[1]), ("both", all)):
        delta = [int(fn(a)) - int(fn(b)) for a, b in zip(left, right, strict=True)]
        result[key] = {
            "gain": delta.count(1),
            "lost": delta.count(-1),
            "net": sum(delta),
            "min_after_drop": sum(delta) - max(delta),
        }
    return result


def copy_stats(logs, cases, mode):
    items = [get(log, "copy", mode) for log in logs]

    def hit(x):
        return x[0] == x[3] and x[3] > x[4]

    assert all(
        x[5] == c["copy"]
        for c, p in zip(cases, items, strict=True)
        for x in p
        if hit(x)
    )
    return {
        "hits": sum(hit(x) for p in items for x in p),
        "both": sum(all(map(hit, p)) for p in items),
        "changed_worlds": sum(a[5] != b[5] for a, b in items),
        "changed_vs_base": sum(
            x[5] != log["scores"]["copy"]["base"][0][5]
            for log, p in zip(logs, items, strict=True)
            for x in p
        ),
        "lost_vs_base": sum(
            hit(log["scores"]["copy"]["base"][0]) and not hit(x)
            for log, p in zip(logs, items, strict=True)
            for x in p
        ),
    }


def diagnose(logs):
    def positive(pair):
        a, b = pair
        return b[1] - b[0] > a[1] - a[0]

    routes = []
    for mode in ("early", "late", "context", "output"):
        shapes = []
        for log in logs:
            h, t, q = [get(log, task, mode) for task in ("first", "two", "natural")]
            direct = all(correct(get(log, "two", "direct")))
            first, two, natural = [all(correct(p)) for p in (h, t, q)]
            shapes.append(
                {
                    "two_without_first": two and not first,
                    "first_without_two": first and not two,
                    "two_without_natural": two and not natural,
                    "natural_without_two": natural and not two,
                    "positive_first_negative_two": positive(h) and not positive(t),
                    "positive_first_direct_pass_negative_two": positive(h)
                    and direct
                    and not positive(t),
                    "both_positive": positive(h) and positive(t),
                    "two_given_direct": two and direct,
                    "two_despite_direct_failure": two and not direct,
                    "wrong_first_right_endpoints": sum(
                        int(x and not y)
                        for x, y in zip(correct(t), correct(h), strict=True)
                    ),
                }
            )
        routes.append((mode, {k: sum(row[k] for row in shapes) for k in shapes[0]}))
    return dict(routes)


def estimate(logs, dim):
    # One independent use of one observation, a direct question and two two-hop forms.
    lengths = [log["tokens"] for log in logs]

    def aggregate(keys):
        sizes = [sum(v[k] for k in keys(w)) for v in lengths for w in ("0", "1")]
        return {"mean": mean(sizes), "median": median(sizes), "max": max(sizes)}

    q = ("first", "two", "natural")
    return {
        "single_slot_fp32_bytes": 4 * dim,
        "sql_reads": len(logs) * 4,
        "base": aggregate(lambda w: q),
        "donor": aggregate(lambda w: ["donor" + w]),
        "context": aggregate(lambda w: [k + ".context" + w for k in q]),
        "decomposed_one": aggregate(lambda w: ["direct" + w]),
        "measured_batch_unpadded_tokens": sum(sum(v.values()) for v in lengths),
    }


def dominates(comps, keys):
    return all(
        v["min_after_drop"] > 0 and v["net"] > 0
        for c in comps.values()
        for k in keys
        for v in c[k].values()
    )


def score(tag, data):
    path = ROOT / f"q{tag}.json.xz"
    raw = path.read_bytes()
    doc = json.loads(lzma.decompress(raw))
    assert doc["tag"] == tag and doc["cases_hash"] == digest(data)
    cases = json.loads(data)["cases"]
    logs = doc["logs"]
    assert len(logs) == len(cases) == 23
    for log, c in zip(logs, cases, strict=True):
        check(log, c)
    perf = {m: {k: summarize(logs, m, q) for k, q in QUERIES.items()} for m in MODES}
    assert all(perf["base"][k]["both"] == 0 for k in QUERIES)
    comps = {
        m: {k: contrasts(logs, q, m) for k, q in QUERIES.items()}
        for m in MODES
        if m != "early"
    }
    copy = {m: copy_stats(logs, cases, m) for m in MODES[:5]}
    attention = {
        k: sum(log["attention"][k] > 0 for log in logs) for k in logs[0]["attention"]
    }
    mismatches = sum(a != b for log in logs for a, b in log["replayed"].values())
    strict = dominates(comps, QUERIES)
    endpoints = dominates(comps, ("two", "natural"))
    assert not strict  # Explicit retrieval saturates the intermediate task.
    return {
        "sha256": digest(raw),
        "weights": doc["weights"],
        "versions": doc["versions"],
        "n": len(cases),
        "cost": estimate(logs, doc["dim"]),
        "performance": perf,
        "versus": comps,
        "details": diagnose(logs),
        "copy": copy,
        "attention_changed": attention,
        "restore_mismatches": mismatches,
        "endpoint_diagnostic_only": endpoints,
        "passed": strict and not mismatches and not copy["early"]["changed_vs_base"],
    }


if __name__ == "__main__":
    data = (ROOT / "cases.json").read_bytes()
    selected = json.loads(data)
    cases = selected["cases"]
    result = {tag: score(tag, data) for tag in ("06", "17")}
    result.update(
        excluded=selected["excluded"],
        distinct_paths=len({tuple(c["edges"]) for c in cases}),
        distinct_first=len({c["edges"][0] for c in cases}),
        distinct_second=len({c["edges"][1] for c in cases}),
        distinct_old_new_pairs=len({tuple(c["names"][1]) for c in cases}),
        cases_hash=digest(data),
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
