"""Evaluator-only identification limits for one additional list example."""

from collections import Counter, defaultdict


def _vectors(values, size):
    rows = tuple(values)
    if len(rows) != size or any(
        not isinstance(row, tuple) or any(type(x) is not int for x in row)
        for row in rows
    ):
        raise ValueError(f"expected {size} integer tuples")
    return rows


def analyze(signatures, history, probes, target, answers):
    """Count distinct answer pairs under a uniform prior over row signatures.

    Each possible reply has a separate MAP decision. Its contribution to the
    success numerator is the largest pair count in that reply's partition.
    A probe guarantees identification iff every partition contains one pair.
    Only residual counts and consistency checks consult the true outputs.
    """
    history = _vectors(history, 3)
    probes = tuple(probes)
    if any(type(i) is not int for i in probes) or sorted(probes) != list(range(3, 8)):
        raise ValueError("probes must be a permutation of rows 3 through 7")
    matches = set()
    for signature in signatures:
        signature = _vectors(signature, 10)
        if signature[:3] == history:
            matches.add(signature)
    if not matches:
        raise ValueError("no signature matches history")

    counts = Counter(s[-2:] for s in matches)
    before = max(counts.values())
    after = before
    guaranteed = []
    partitions = []
    for i in probes:
        groups = defaultdict(Counter)
        for s in matches:
            groups[s[i]][s[-2:]] += 1
        if all(len(pairs) == 1 for pairs in groups.values()):
            guaranteed.append(i)
        after = max(after, sum(max(pairs.values()) for pairs in groups.values()))
        partitions.append(groups)

    target = _vectors(target, 2)
    answers = _vectors(answers, 5)
    actual = dict(zip(probes, answers, strict=True))
    if history + tuple(actual[i] for i in range(3, 8)) + target not in matches:
        raise ValueError("true outputs must jointly match a consistent signature")
    return {
        "count": len(matches),
        "pairs": len(counts),
        "guaranteed": guaranteed,
        "before": before / len(matches),
        "after": after / len(matches),
        "residual": [
            len(groups[y]) for groups, y in zip(partitions, answers, strict=True)
        ],
    }
