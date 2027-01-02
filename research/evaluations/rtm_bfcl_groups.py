"""Independent label-free BFCL grouping using a union of overlapping row sets."""

import json
from collections import Counter, defaultdict


def _canonical(value):
    if isinstance(value, str):
        return " ".join(value.lower().split())
    if isinstance(value, list):
        return [_canonical(elem) for elem in value]
    if isinstance(value, dict):
        return {key: _canonical(elem) for key, elem in value.items()}
    return value


def _index(rows):
    names = defaultdict(set)
    definitions = defaultdict(set)
    questions = defaultdict(set)
    for i, row in enumerate(rows):
        questions[json.dumps(_canonical(row["question"]), sort_keys=True)].add(i)
        for tool in row["function"]:
            name = _canonical(tool["name"])
            if not isinstance(name, str) or not name:
                raise ValueError("Missing tool name")
            names[name].add(i)
            definition = _canonical([tool["description"], tool["parameters"]])
            definitions[json.dumps(definition, sort_keys=True)].add(i)
    return names, definitions, questions


def _join(n, *indexes):
    parent = list(range(n))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for index in indexes:
        for members in index.values():
            leader = root(min(members))
            for i in members:
                other = root(i)
                parent[max(leader, other)] = min(leader, other)
                leader = min(leader, other)
    return [root(i) for i in range(n)]


def groups(rows: list[dict]) -> list[int]:
    """Map each row to its component's first zero-based occurrence."""
    return _join(len(rows), *_index(rows))


def audit(rows: list[dict]) -> list[int]:
    """Fail closed on deviations from the inventory in docs/public-tool-split.md."""
    if len(rows) != 200:
        raise ValueError("Expected 200 public Multiple questions")
    counts = Counter(len(row["function"]) for row in rows)
    if counts != {2: 79, 3: 85, 4: 36}:
        raise ValueError("Candidate counts changed")

    indexes = _index(rows)
    if tuple(map(len, indexes)) != (442, 478, 196):
        raise ValueError("Name, definition or question counts changed")
    names = indexes[0]
    linked = set().union(*(s for s in names.values() if len(s) > 1))
    if len(linked) != 109 or sum(map(len, names.values())) != 557:
        raise ValueError("Tool name overlap changed")
    if len(set(_join(len(rows), names))) != 97:
        raise ValueError("Name component count changed")

    labels = _join(len(rows), *indexes)
    sizes = Counter(labels)
    if sorted(sizes.values(), reverse=True) != [95, 5, 3, 2, 2, 2] + [1] * 91:
        raise ValueError("Combined component sizes changed")
    for index in indexes:
        for members in index.values():
            if len({labels[i] for i in members}) != 1:
                raise ValueError("Cross-component overlap")
    return labels
