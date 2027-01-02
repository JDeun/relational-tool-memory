"""Check BFCL aggregates by replaying the sealed choices as sets of row indices."""

import hashlib
import json
import lzma
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

SOURCES = ("lexical", "q06-pair", "q17-pair", "q06-fields")
TAGS = ("06", "17")
LEXICAL = ("bm25", "field", "char", "vote")
METHODS = ("base", "middle", "copy", "aligned", "slot", "swap", "external")
FIELDS = ("full", "name", "anonymous", "noargs")


def require(ok):
    if not ok:
        raise ValueError("Aggregate verification failed")


def answers(questions, labels):
    # Build candidate addresses first, then fill them in answer-file order.
    addresses = {}
    for i, q in enumerate(questions):
        key = q["id"]
        names = [f["name"] for f in q["function"]]
        require(key not in addresses and len(set(names)) == len(names))
        addresses[key] = i, names
    result = [None] * len(questions)
    for label in labels:
        key = label["id"]
        require(key in addresses)
        i, names = addresses.pop(key)
        truth = label["ground_truth"]
        require(len(truth) == 1 and len(truth[0]) == 1)
        name = next(iter(truth[0]))
        require(name in names)
        result[i] = names.index(name)
    require(not addresses)
    return result


def mapping(e, method):
    # Dict insertion order retains presentation order for breaking score ties.
    columns = e["scores"]
    if method == "external":
        values = [
            (m + b) / 2 for m, b in zip(columns["middle"], columns["base"], strict=True)
        ]
    else:
        values = columns[method]
    require(all(math.isfinite(v) for v in values))
    return dict(zip(e["order"], values, strict=True))


def top(scores):
    maximum = max(scores.values())
    winners = [index for index, value in scores.items() if value == maximum]
    return winners[0], len(winners) > 1


def decisions(a, b, method, answer):
    p = mapping(a, method)
    q = mapping(b, method)
    require(p.keys() == q.keys())
    first, ft = top(p)
    second, st = top(q)
    combined, mt = top({index: (p[index] + q[index]) / 2 for index in p})
    return {
        "first": first == answer,
        "second": second == answer,
        "both": first == second == answer,
        "mean": combined == answer,
        "same_candidate": first == second,
        "same_slot": a["order"].index(first) == b["order"].index(second),
        "first_tie": ft,
        "second_tie": st,
        "mean_tie": mt,
        "one": (first == answer) ^ (second == answer),
        "neither": answer not in (first, second),
    }


def index_sources(summary, folder, questions):
    paths = {}
    labels = {}
    ordering = {}
    for name in SOURCES:
        blob = (folder / (name + ".json.xz")).read_bytes()
        require(hashlib.sha256(blob).hexdigest() == summary["sources"][name]["sha256"])
        obj = json.loads(lzma.decompress(blob))
        require(
            obj["run"] == name
            and obj["question_sha256"] == summary["sha256"]["questions"]
        )
        table = {}
        views = (
            set(FIELDS) | {"rotated"}
            if name == "lexical"
            else set(FIELDS[1:])
            if name == "q06-fields"
            else {"full", "rotated"}
        )
        for e in obj["entries"]:
            i, v = e["row"], e["view"]
            require(v in views and 0 <= i < len(questions) and (i, v) not in table)
            require(labels.setdefault(i, e["group"]) == e["group"])
            order = e["order"]
            require(sorted(order) == list(range(len(questions[i]["function"]))))
            original = order[-1:] + order[:-1] if v == "rotated" else order
            require(ordering.setdefault(i, original) == original)
            table[i, v] = e
        require(len(table) == len(views) * len(questions))
        paths[name] = table
    clusters = defaultdict(set)
    for i, label in labels.items():
        clusters[label].add(i)
    require(all(min(g) == key for key, g in clusters.items()))
    require(Counter(map(len, clusters.values())) == {1: 91, 2: 3, 3: 1, 5: 1, 95: 1})
    return paths, list(clusters.values())


def replay(paths, truth):
    hits = defaultdict(lambda: defaultdict(set))
    fields = defaultdict(lambda: defaultdict(set))
    for i, y in enumerate(truth):
        for src, prefix, methods in (
            ("lexical", "", LEXICAL),
            ("q06-pair", "06_", METHODS),
            ("q17-pair", "17_", METHODS),
        ):
            entries = paths[src]
            for method in methods:
                key = prefix + method
                flags = decisions(entries[i, "full"], entries[i, "rotated"], method, y)
                for metric, correct in flags.items():
                    hits[key][metric].update([i] if correct else [])
                if src == "lexical" or key == "06_base":
                    for v in FIELDS:
                        table = (
                            paths["q06-fields"]
                            if key == "06_base" and v != "full"
                            else entries
                        )
                        choice, _ = top(mapping(table[i, v], method))
                        fields[key][v].update([i] if choice == y else [])
    return hits, fields


def margins(left, right, clusters):
    wins = left - right
    losses = right - left
    changes = (
        [len(wins - g) - len(losses - g) for g in clusters] if len(clusters) > 1 else []
    )
    return {
        "gap": len(wins) - len(losses),
        "gain": len(wins),
        "loss": len(losses),
        "leave_group_min": min(changes, default=None),
        "leave_group_max": max(changes, default=None),
    }


def tally(hits, fields, subset, clusters):
    parts = [g & subset for g in clusters if g & subset]
    scores = {
        key: {metric: len(h & subset) for metric, h in by_metric.items()}
        for key, by_metric in hits.items()
    }
    counts = {}
    for key, columns in fields.items():
        row = {k: len(column & subset) for k, column in columns.items()}
        for v in FIELDS[1:]:
            row["full_only_against_" + v] = len((columns["full"] - columns[v]) & subset)
            row["alternative_only_against_full_" + v] = len(
                (columns[v] - columns["full"]) & subset
            )
        counts[key] = row
    pairs = [("17_base", "06_base"), ("17_aligned", "06_aligned")]
    for t in TAGS:
        pairs.extend(
            (t + "_aligned", t + "_" + arm)
            for arm in ("base", "slot", "swap", "external", "middle")
        )
        pairs.extend(
            (t + "_" + arm, ref) for arm in ("base", "aligned") for ref in LEXICAL
        )
    diffs = {
        a + "_vs_" + b: {
            k: margins(hits[a][k] & subset, hits[b][k] & subset, parts)
            for k in ("first", "second", "both", "mean")
        }
        for a, b in pairs
    }
    return {
        "n": len(subset),
        "groups": len(parts),
        "scores": scores,
        "fields": counts,
        "differences": diffs,
    }


def verdict(hits, subsets, clusters, tag):
    failed = []
    for metric in ("both", "mean"):
        left = hits[tag + "_aligned"][metric]
        for method in ("base", "slot"):
            right = hits[tag + "_" + method][metric]
            for part in ("all", "large", "rest"):
                test = subsets[part]
                remaining = [test]
                if part == "all":
                    remaining.extend(test - g for g in clusters)
                if any(len(left & s) <= len(right & s) for s in remaining):
                    failed.append([part, method, metric])
    return sorted(failed)


def verify(question_file, answer_file, summary_file):
    summary = json.loads(summary_file.read_bytes())

    def read(p, k):
        data = p.read_bytes()
        require(hashlib.sha256(data).hexdigest() == summary["sha256"][k])
        return [json.loads(line) for line in data.splitlines()]

    q = read(question_file, "questions")
    truth = answers(q, read(answer_file, "answers"))
    require(len(truth) == 200)
    paths, clusters = index_sources(summary, summary_file.parent, q)
    hits, fields = replay(paths, truth)
    all_rows = set(range(len(q)))
    major = max(clusters, key=len)
    subsets = {"all": all_rows, "large": major, "rest": all_rows - major}
    for n in (2, 3, 4):
        subsets[str(n)] = {i for i, item in enumerate(q) if len(item["function"]) == n}
    for name, subset in subsets.items():
        table = tally(hits, fields, subset, clusters)
        for field, actual in table.items():
            require(summary["parts"][name][field] == actual)
    rejected = []
    for tag in TAGS:
        failures = verdict(hits, subsets, clusters, tag)
        require(sorted(summary["gate"][tag]["failures"]) == failures)
        require(summary["gate"][tag]["passed"] is (not failures))
        rejected.extend(failures)
    require(summary["continue_candidate"] is (not rejected))


if __name__ == "__main__":
    try:
        verify(*(Path(p) for p in sys.argv[1:]))
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        EOFError,
        ArithmeticError,
        lzma.LZMAError,
    ):
        raise SystemExit("Independent BFCL aggregate audit failed") from None
    print("Independent BFCL aggregate audit passed")
