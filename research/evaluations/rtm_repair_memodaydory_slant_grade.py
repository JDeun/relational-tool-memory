"""Independent scalar audit and public bilingual grading for Slant."""

from hashlib import sha256
from itertools import product

X = (1, 2, 4, 8, 7, 11, 13, 14)
SEEDS = ("991001", "991002")
ARMS = (
    "raw",
    "balanced",
    "folded",
    "memory",
    "memoryBalanced",
    "plain",
    "edited",
    "withdrawn",
    "restored",
    "reverse",
    "irrelevant",
    "rawIrrelevant",
    "posterior",
    "prior",
)


def _same(got, want):
    if type(got) is not type(want):
        return False
    if type(want) is list:
        return len(got) == len(want) and all(
            _same(a, b) for a, b in zip(got, want, strict=True)
        )
    if type(want) is dict:
        return got.keys() == want.keys() and all(
            _same(got[k], v) for k, v in want.items()
        )
    return got == want


def _world(t, x, a, p, j):
    low = 15 - x if (t + X.index(x) + a + p) % 2 else x

    def pair(u):
        key = f"slant-v1/{t}/{x}/{a}/{p}/{u}".encode()
        b = sha256(key).digest()[0] & 1
        return [[u, 0, b], [u, 1, b ^ p ^ ((u >> j) & 1)]]

    row = {
        "x": x,
        "past": pair(0) + [[x, 0, a]],
        "chosen": 16 + low,
        "probes": [pair(16 + low), pair(31)],
    }
    return row, a ^ p ^ ((x >> j) & 1)


def _audit(episodes, targets):
    schedule = product(range(4), X, range(2), range(2), range(4))
    if any(type(c) is not list or len(c) != 512 for c in (episodes, targets)):
        raise ValueError("Expected 512 validation episodes and 512 labels")
    tools, weights, prior = [], [], []
    for i, (t, x, a, p, j) in enumerate(schedule):
        row, target = _world(t, x, a, p, j)
        if not _same(episodes[i], row) or not _same(targets[i], target):
            raise ValueError(f"Schedule mismatch at {i}")
        # Recover the answer from the visible pair. Input 31, in contrast,
        # has identical low bits and leaves every selector possible.
        first, second = row["probes"][0]
        base = row["past"][2][2]
        if base ^ first[2] ^ second[2] ^ int(first[0] - 16 != x) != target:
            raise ValueError("Chosen check is not decisive")
        polarity = row["past"][0][2] ^ row["past"][1][2]
        prior.append(base ^ polarity ^ int(x.bit_count() == 3))
        tools.append(t)
        weights.append(x.bit_count())
    return tools, weights, prior


def _keys(obj, keys):
    if type(obj) is not dict or obj.keys() != set(keys):
        raise ValueError("Unexpected grading keys")


def _counts(record, raw, balanced, targets, tools, weights):
    bits, defer = record["bits"], record["defer"]
    n = len(bits)
    hits = [int(b) == targets[i // 2] for i, b in enumerate(bits)]
    fixes = sum(hit and bits[i] != raw[i] for i, hit in enumerate(hits))
    losses = sum(not hit and bits[i] != raw[i] for i, hit in enumerate(hits))
    correct = sum(hits)

    def by(group):
        return {
            str(key): sum(
                hits[2 * i] + hits[2 * i + 1] for i, v in enumerate(group) if v == key
            )
            for key in sorted(set(group))
        }

    by_tool = by(tools)
    deferred = defer.count("1")
    return {
        "correct": correct,
        "deferred": deferred,
        "answered": n - deferred,
        "answeredCorrect": sum(hit and defer[i] == "0" for i, hit in enumerate(hits)),
        "bothLanguagesCorrect": sum(hits[i] and hits[i + 1] for i in range(0, n, 2)),
        "fixedVsRaw": fixes,
        "lostVsRaw": losses,
        "flipsVsBalanced": sum(a != b for a, b in zip(bits, balanced, strict=True)),
        "language": {
            name: {"correct": sum(hits[k::2]), "deferred": defer[k::2].count("1")}
            for k, name in enumerate(("en", "ko"))
        },
        "byTool": by_tool,
        "leaveOneToolOut": {t: correct - v for t, v in by_tool.items()},
        "byBitCount": by(weights),
    }


def _seed(pred, targets, tools, weights, prior):
    n = 2 * len(targets)
    _keys(pred, ARMS)
    for record in pred.values():
        _keys(record, ("bits", "defer"))
        if any(
            type(s) is not str or len(s) != n or set(s) - {"0", "1"}
            for s in record.values()
        ):
            raise ValueError("Invalid bilingual bitstring")
    raw, balanced = pred["raw"]["bits"], pred["balanced"]["bits"]
    arms = {
        k: _counts(v, raw, balanced, targets, tools, weights) for k, v in pred.items()
    }
    if arms["posterior"]["correct"] != n:
        raise ValueError("Exact posterior failed")
    if 4 * arms["prior"]["correct"] != 3 * n or pred["prior"]["bits"] != "".join(
        str(y) * 2 for y in prior
    ):
        raise ValueError("Prior disagrees with visible majority")
    gap = arms["balanced"]["correct"] - arms["raw"]["correct"]
    checks = {
        "gain": 20 * gap >= n,
        "accuracy": 10 * arms["balanced"]["correct"] >= 9 * n,
        "edited": 10 * arms["edited"]["flipsVsBalanced"] >= 9 * n,
        "withdrawn": arms["withdrawn"]["deferred"] == n,
        "restored": pred["restored"]["bits"] == balanced,
    }
    return {
        "arms": arms,
        "gain": gap,
        "checks": checks,
        "improved": all(checks.values()),
        "deferRestored": pred["restored"]["defer"] == pred["balanced"]["defer"],
    }


def grade(episodes, targets, predictions):
    """Report forced-decision counts. Each episode appears in two languages."""
    tools, weights, prior = _audit(episodes, targets)
    _keys(predictions, SEEDS)
    results = {k: _seed(predictions[k], targets, tools, weights, prior) for k in SEEDS}
    return {
        "episodes": len(episodes),
        "rows": 2 * len(episodes),
        "rowsPerTool": 2 * tools.count(tools[0]),
        "rowsPerBitCount": 2 * weights.count(1),
        "seeds": results,
        "improved": all(s["improved"] for s in results.values()),
        "adopted": False,
    }
