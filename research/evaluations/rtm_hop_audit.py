"""Check annotated transfers by content, disclosing only aggregate counts."""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict

import rtm_hop_source as source
from rtm_hop_source import norm


def _contains(tokens, words):
    """A contiguous field of whole words, not a substring or unordered overlap."""
    n = len(words)
    return any(tokens[j : j + n] == words for j in range(len(tokens) - n + 1))


def _steps_match(record, parent):
    steps = parent["question_decomposition"]
    if len(steps) < 3:
        return False
    expanded = list(steps[:2])
    details = steps[-1].get("details")
    expanded.extend(details if details else steps[2:])
    upstream = sorted((norm(s["question"]), norm(s["answer"])) for s in expanded)
    annotated = sorted((norm(q), norm(v)) for q, v in record["sub_task"].items())
    return upstream == annotated and norm(parent["answer"]) == norm(record["answer"])


def _chain(record):
    tasks = record["sub_task"]
    tools = record["tools"]
    if set(tasks) != set(tools):
        return ()
    names = sorted(norm(tool["name"]) for tool in tools.values())
    if any(x == y for x, y in itertools.pairwise(names)):
        return ()
    # Canonical field order makes this check independent of JSON insertion order.
    public = [norm(record["question"]).split()]
    public.extend(
        norm(json.dumps(spec, ensure_ascii=False, sort_keys=True)).split()
        for spec in tools.values()
    )
    annotations = {q: norm(q).split() for q in tasks}
    owners = defaultdict(list)
    for label, value in tasks.items():
        owners[norm(value)].append(label)

    transfers = set()
    for text, producers in owners.items():
        if len(producers) != 1 or not any(ch.isalpha() for ch in text):
            continue
        words = text.split()
        if sum(map(len, words)) < 4 or any(
            _contains(tokens, words) for tokens in public
        ):
            continue
        hits = {q for q, tokens in annotations.items() if _contains(tokens, words)}
        if len(hits) == 1 and producers[0] not in hits:
            transfers.add((producers[0], hits.pop()))
    if len(transfers) != 2:
        return ()
    # Recover the unique source, internal vertex and destination of the path.
    outgoing = {a for a, _ in transfers}
    incoming = {b for _, b in transfers}
    start, mid, end = outgoing - incoming, outgoing & incoming, incoming - outgoing
    if any(len(nodes) != 1 for nodes in (start, mid, end)):
        return ()
    a, b, c = start.pop(), mid.pop(), end.pop()
    return ((a, b), (b, c))


def independent(records, more):
    """Return both ordered edges for each independently verified host."""
    hosts = defaultdict(list)
    parents = defaultdict(list)
    for obj in records:
        hosts[norm(obj["question"])].append(obj)
    for obj in more:
        parents[norm(obj["question"])].append(obj)
    verified = {}
    for name in hosts.keys() & parents.keys():
        if len(hosts[name]) != 1 or len(parents[name]) != 1:
            continue
        record = hosts[name][0]
        if _steps_match(record, parents[name][0]):
            graph = _chain(record)
            if graph:
                verified[record["question"]] = graph
    return verified


def audit(records, more, expected=622):
    verified = independent(records, more)
    # The primary implementation appears only in the final comparison.
    actual = {}
    for record, parent in source.pairs(records, more):
        if source.eligible(record, parent):
            labels = list(record["sub_task"])
            actual[record["question"]] = tuple(
                (labels[i], labels[j]) for i, j in source.path(record)
            )
    if len(verified) != expected or actual != verified:
        raise ValueError("transfer audit mismatch")
    return {
        "eligible": len(verified),
        "edges": sum(map(len, verified.values())),
        "passed": True,
    }


if __name__ == "__main__":
    try:
        if len(sys.argv) != 3:
            raise ValueError("two source files required")
        result = audit(*source.read_sources(*sys.argv[1:]))
    except (
        AssertionError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        ValueError,
        OSError,
    ):
        raise SystemExit("Transfer audit failed") from None
    print(json.dumps(result, sort_keys=True))
