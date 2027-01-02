"""Rebuild option indices from source annotations and check each reported count."""

import json
import random
import sys
from pathlib import Path

from rtm_hop_audit import independent
from rtm_hop_links import allocate
from rtm_hop_source import norm, read_sources, unique

CONDITIONS = ("normal", "reordered", "hidden", "masked", "bad")
TAGS = ("06", "17")


def _require(test):
    if not test:
        raise ValueError("transfer count mismatch")


def reference(batch, graphs, repeat):
    """Shuffle canonical positions in a stream shared by both edges of all rows."""
    rng = random.Random(508104001 + repeat)
    firsts = {}
    targets = []
    for i, (record, family) in enumerate(batch):
        firsts.setdefault(family, i)
        chain = graphs[record["question"]]
        _require(len(chain) == 2 and chain[0][1] == chain[1][0])
        by_name = {norm(spec["name"]): label for label, spec in record["tools"].items()}
        _require(len(by_name) == len(record["tools"]))
        ordered = [by_name[key] for key in sorted(by_name)]
        for upstream, downstream in chain:
            candidates = ordered.copy()
            candidates.remove(upstream)
            position = candidates.index(downstream)
            permutation = list(range(len(candidates)))
            rng.shuffle(permutation)
            targets.append((permutation.index(position), len(permutation)))
    return targets, {"all": set(range(len(batch))), "primary": set(firsts.values())}


def _hits(choices, targets):
    _require(isinstance(choices, list) and len(choices) == len(targets))
    first, second = set(), set()
    for j, (selected, (correct, size)) in enumerate(zip(choices, targets, strict=True)):
        _require(type(selected) is int and 0 <= selected < size)
        if selected == correct:
            (first if j % 2 == 0 else second).add(j // 2)
    return {"first": first, "second": second, "both": first & second}


def check_counts(views, counts, targets, subsets):
    """The reverse-order predictions already use the original shuffled indices."""
    _require(set(views) == set(CONDITIONS))
    checks = 0
    for condition in CONDITIONS:
        methods = views[condition]
        _require(bool(methods))
        for label in subsets:
            _require(set(counts[label][condition]) == set(methods))
        for method, choices in methods.items():
            hits = _hits(choices, targets)
            for scope, subset in subsets.items():
                entries = counts[scope][condition][method]
                for name, ids in hits.items():
                    value = entries[name]
                    _require(type(value) is int and value == len(ids & subset))
                    checks += 1
    return checks


def recount(records, more, raw_a, raw_b, summary):
    batches = allocate(records, more)[:2]
    graphs = independent(records, more)
    _require(len(batches) == 2 and all(batches))
    checks = 0
    sizes = []
    for j, raw in enumerate((raw_a, raw_b)):
        _require(type(raw["repeat"]) is int and raw["repeat"] == j)
        _require(set(raw["runs"]) == set(TAGS))
        targets, subsets = reference(batches[j], graphs, j)
        sizes.append({name: len(ids) for name, ids in subsets.items()})
        for tag in TAGS:
            _require(len(summary[tag]) == 2)
            checks += check_counts(
                raw["runs"][tag]["choices"], summary[tag][j]["counts"], targets, subsets
            )
    return {"passed": True, "checked_counts": checks, "sizes": sizes}


if __name__ == "__main__":
    try:
        _require(len(sys.argv) == 6)
        sources = read_sources(*sys.argv[1:3])
        archives = [
            json.loads(Path(p).read_bytes(), object_pairs_hook=unique)
            for p in sys.argv[3:]
        ]
        result = recount(*sources, *archives)
    except (
        AssertionError,
        LookupError,
        ValueError,
        TypeError,
        AttributeError,
        OSError,
    ):
        raise SystemExit("Transfer recount failed") from None
    print(json.dumps(result, sort_keys=True))
