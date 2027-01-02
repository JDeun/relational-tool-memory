"""WHITEFACE. Verify threshold visits by growing a sorted interval."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

N = 12
THRESHOLDS = (4, 6, 9)


class Trace(NamedTuple):
    order: tuple
    stop: int
    decision: bool


def reference(votes, k, scores):
    """Explicitly rerank the unvisited items at every step."""
    remaining = set(range(len(votes)))
    order = []
    need = k
    while 0 < need <= len(remaining):
        rank = sorted(remaining, key=lambda i: (-scores[i], i))
        index = rank[need - 1]
        remaining.remove(index)
        order.append(index)
        need -= votes[index]
    return Trace(tuple(order), len(order), need == 0)


def interval(votes, k, ranking):
    """Before each visit, exactly need-1 unvisited items rank above it.

    A yes moves to the best as-yet-unvisited neighbor on the higher
    side of the block, a no to its lower side. Crossing a boundary ends
    the vote. No unseen response is read to choose the next item.
    """
    left = right = j = k - 1
    order = []
    while True:
        index = ranking[j]
        order.append(index)
        if votes[index]:
            if left == 0:
                return Trace(tuple(order), len(order), True)
            left -= 1
            j = left
        else:
            if right + 1 == len(ranking):
                return Trace(tuple(order), len(order), False)
            right += 1
            j = right


def in_order(votes, k):
    yes = 0
    for count, bit in enumerate(votes, 1):
        yes += bit
        if yes >= k or yes + len(votes) - count < k:
            return Trace(tuple(range(count)), count, yes >= k)
    raise AssertionError("invalid threshold")


def compare(n, k):
    # Only ranks matter. Use strict integer scores in decreasing input order.
    scores = tuple(range(n, 0, -1))
    ranking = tuple(sorted(range(n), key=lambda i: (-scores[i], i)))
    hist = Counter()
    examples = {}
    stopped = Counter()
    base = Counter()
    accepted = 0
    for votes in product((0, 1), repeat=n):
        slow = reference(votes, k, scores)
        fast = interval(votes, k, ranking)
        direct = in_order(votes, k)
        assert fast == slow
        assert fast.decision == direct.decision == (sum(votes) >= k)
        assert fast.stop == len(set(fast.order))
        accepted += fast.decision
        extra = fast.stop - direct.stop
        hist[extra] += 1
        stopped[fast.stop] += 1
        base[direct.stop] += 1
        if extra not in examples:
            examples[extra] = {
                "votes": "".join(map(str, votes)),
                "extra": extra,
                "interval": fast._asdict(),
                "input": direct._asdict(),
            }
    total = sum(hist.values())
    assert total == 2**n
    return {
        "n": n,
        "k": k,
        "tables": total,
        "accepted": accepted,
        "mismatches": 0,
        "best": examples[min(hist)],
        "worst": examples[max(hist)],
        "extra_histogram": dict(hist),
        "interval_stops": dict(stopped),
        "input_stops": dict(base),
        "fewer": sum(mass for extra, mass in hist.items() if extra < 0),
        "equal": hist[0],
        "more": sum(mass for extra, mass in hist.items() if extra > 0),
        "uniform_mean_extra": Q(sum(d * mass for d, mass in hist.items()), total),
    }


def study():
    rows = {str(k): compare(N, k) for k in THRESHOLDS}
    return {
        "rows": rows,
        "checked": sum(row["tables"] for row in rows.values()),
        "index_base": 0,
        "all_match": all(not row["mismatches"] for row in rows.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
