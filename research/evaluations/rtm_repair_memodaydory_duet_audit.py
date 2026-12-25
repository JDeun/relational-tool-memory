"""Pure scalar regrading from the validation schedule and isolated observations.

The schedule checks the archived calls only. A view is keyed by its own
evidence, tool and query, never by the hidden selector, true response, row
position or any other branch's response.
"""

from collections import defaultdict
from hashlib import sha256

_X = (3, 5, 6, 9, 10, 12)
_SIZES = {"before": 4, "chosen": 2, "orthogonal": 2, "irrelevant": 4, "withdrawn": 4}
_N = 8 * len(_X) * 2 * 2 * 4


def _bit(mask, selector):
    return int(f"{mask:05b}"[-1 - selector])


def _expected(index):
    prefix, j = divmod(index, 4)
    prefix, p = divmod(prefix, 2)
    prefix, a = divmod(prefix, 2)
    tool, position = divmod(prefix, len(_X))
    t = tool + 8
    x = _X[position]
    same = x if (t + position + a + p) % 2 == 0 else 15 - x
    cross = next(m for m in _X if m != x and m + x != 15)

    def pair(u):
        key = f"duet-v1/{t}/{x}/{a}/{p}/{u}".encode()
        base = sha256(key).digest()[0] % 2
        effect = int(_bit(u, j) != p)
        return [[u, 0, base], [u, 1, (base + effect) % 2]]

    row = {
        "x": x,
        "past": pair(0) + [[x, 0, a]],
        "probes": [pair(16 + m) for m in (same, cross, 15)],
        "chosen": 16 + same,
    }
    return t, j, row, (a + p + _bit(x, j)) % 2


def _identical(actual, expected):
    # Python's ordinary equality accepts e.g. True == 1 and 0.0 == 0.
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(
            _identical(actual[k], v) for k, v in expected.items()
        )
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _identical(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def _views(row):
    chosen, orthogonal, irrelevant = row["probes"]
    return {
        "before": [],
        "chosen": chosen,
        "orthogonal": orthogonal,
        "irrelevant": irrelevant,
        "withdrawn": chosen[:1],
    }


def _support(records):
    # A single setting has an unconstrained baseline. Only pairs restrict
    # the selector. The pair at input zero independently fixes polarity.
    values = {(u, s): y for u, s, y in records}
    paired = {u for u, s in values if s == 0 and (u, 1) in values}
    polarity = values[0, 0] ^ values[0, 1]
    return {
        j
        for j in range(4)
        if all(_bit(u, j) == (values[u, 0] ^ values[u, 1] ^ polarity) for u in paired)
    }


def _read(row):
    first, second = row["probes"][0]
    swap = first[0] - 16 != row["x"]
    return (row["past"][-1][2] + first[2] + second[2] + swap) % 2


def _summarize(rows):
    tables = {name: defaultdict(list) for name in _SIZES}
    joint_unique = 0
    for t, j, row, y in rows:
        prediction = _read(row)
        for name, extra in _views(row).items():
            records = tuple(map(tuple, row["past"] + extra))
            tables[name][t, row["x"], records].append((j, y, prediction))
        # Diagnostic only. A hypothetical join of these responses would
        # expose the selector. No arm uses this join to make a prediction.
        joined = row["past"] + row["probes"][0] + row["probes"][1]
        joint_unique += int(_support(joined) == {j})

    n = len(rows)
    hits, groups, ambiguous, selectors = {}, {}, {}, {}
    for name, table in tables.items():
        shape = _SIZES[name]
        groups[name] = len(table)
        hits[name] = ambiguous[name] = 0
        for (_, _, records), outcomes in table.items():
            possible = _support(records)
            if (
                len(possible) != shape
                or len(outcomes) != shape
                or possible != {j for j, _, _ in outcomes}
            ):
                raise ValueError(f"Selector support mismatch in {name}")
            positives = sum(y for _, y, _ in outcomes)
            negatives = shape - positives
            if name == "chosen":
                if min(positives, negatives) != 0:
                    raise ValueError("Chosen check left two possible target outcomes")
            elif positives != negatives:
                raise ValueError(f"Unexpected target information in {name}")
            hits[name] += max(positives, negatives)
            ambiguous[name] += int(min(positives, negatives) > 0)
        selectors[name] = shape

    # Each orthogonal history indexes two different selectors yielding
    # opposite outcomes. This matching uses every validation row once.
    pairs = len(tables["orthogonal"])
    both = sum(
        all(y == pred for _, y, pred in outcomes)
        for outcomes in tables["orthogonal"].values()
    )
    cross_pairs = sum(
        sum(y for _, y, _ in values) * sum(1 - y for _, y, _ in values)
        for values in tables["before"].values()
    )
    if 2 * pairs != n or both != pairs or cross_pairs != n or joint_unique != n:
        raise ValueError("Matched history or isolated check mismatch")
    return {
        "rows": n,
        "counts": hits,
        "groups": groups,
        "ambiguous": ambiguous,
        "selectorsPerHistory": selectors,
        "matchedPairs": pairs,
        "bothCorrectDirect": both,
        "allOppositePairs": cross_pairs,
        "selectorUniqueIfJoined": joint_unique,
    }


def audit(episodes, targets):
    """Validate all calls, then calculate ceilings by grouping visible histories."""
    if any(type(col) is not list or len(col) != _N for col in (episodes, targets)):
        raise ValueError("Expected two complete 768-row validation lists")
    rows = []
    for i, (episode, target) in enumerate(zip(episodes, targets, strict=True)):
        t, j, expected, answer = _expected(i)
        if not _identical(episode, expected) or not _identical(target, answer):
            raise ValueError(f"Unexpected validation record at {i}")
        rows.append((t, j, episode, target))
    return _summarize(rows)
