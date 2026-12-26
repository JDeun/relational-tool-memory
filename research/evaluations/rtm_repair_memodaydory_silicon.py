"""SILICON. Exact memory needed for predictions and source-specific corrections.

Only the state and the source index are available to an edit. An external
event store that returns the previous observation changes this interface.
At refinement depth d, two words share a label iff every edit sequence of
length at most d gives the same output. This follows by induction on the
first edit. Stable labels give a sufficient machine via the quotient edges.
Any two different labels have a distinguishing query after finitely many
edits and therefore cannot be stored as a single deterministic state.
"""

import json
from fractions import Fraction as Q
from itertools import combinations, product

SIGNS = (-1, 1)
SOURCES = ("T0a", "T0b", "T1a", "T1b", "Ja", "Jb")
HISTORIES = tuple(product(SIGNS, repeat=len(SOURCES)))
BRANCHES = {
    "before": ("now",),
    "copy": ("now", "copy"),
    "fresh": ("now", "J-", "J+"),
    "both": ("now", "copy", "J-", "J+"),
}


def edit(z, index):
    """Flipping the second observed sign negates its pair product."""
    if not 0 <= index < len(SOURCES):
        raise IndexError(index)
    return z[:index] + (-z[index],) + z[index + 1 :]


def bias(events, ratio):
    odds = Q(ratio) ** sum(events)
    return (odds - 1) / (odds + 1)


def means(z, branch):
    # The error signs have product mean (3/4)(2/3) = 1/2. On T,
    # multiplying by the cause alignment 2/3 gives 1/3. The likelihood
    # ratios for positive votes are thus 2 (T) and 3 (J).
    if branch not in BRANCHES["both"]:
        raise ValueError(branch)
    # A copied Ja always refers to z[4] after any edits. The deterministic
    # duplicate has likelihood one and contributes no new vote.
    extra = {"J-": (-1,), "J+": (1,)}.get(branch, ())
    a = bias(z[:2], 2)
    b = bias(z[2:4], 2)
    w = bias(z[4:] + extra, 3)
    # (S0 W, S1 W, W) is uniform and its observation likelihood factors.
    return a * w, b * w, a * b, w


def outputs(z, branches, mode):
    values = tuple(x for k in branches for x in means(z, k))
    if mode == "mean":
        return values
    if mode == "sign":
        return tuple(1 if x >= 0 else -1 for x in values)
    raise ValueError(mode)


def partition(keys):
    ids = {}
    return tuple(ids.setdefault(k, len(ids)) for k in keys)


def refine(labels, edges):
    levels = [labels]
    while True:
        old = levels[-1]
        new = partition(
            (old[i], tuple(old[j] for j in row)) for i, row in enumerate(edges)
        )
        if old == new:
            return levels
        levels.append(new)


def quotient(labels, edges):
    table = {}
    for i, row in enumerate(edges):
        step = tuple(labels[j] for j in row)
        if table.setdefault(labels[i], step) != step:
            raise ArithmeticError("inconsistent quotient transition")
    return [table[i] for i in range(len(table))]


def witness(i, j, depth, levels, edges, values, branches):
    pair = [i, j]
    word = []
    for d in range(depth - 1, -1, -1):
        for action, (a, b) in enumerate(zip(edges[i], edges[j], strict=True)):
            if levels[d][a] != levels[d][b]:
                word.append(SOURCES[action])
                i, j = a, b
                break
        else:
            raise ArithmeticError("missing separating action")
    index = next(
        k for k, (x, y) in enumerate(zip(values[i], values[j], strict=True)) if x != y
    )
    return {
        "pair": pair,
        "after": [i, j],
        "word": word,
        "branch": branches[index // 4],
        "q": index % 4,
        "values": [values[i][index], values[j][index]],
    }


def measure(mode, branches, edges):
    values = [outputs(z, branches, mode) for z in HISTORIES]
    levels = refine(partition(values), edges)
    counts = [len(set(labels)) for labels in levels]
    splits = [0] * len(levels)
    witnesses = {}
    for i, j in combinations(range(len(HISTORIES)), 2):
        for d, labels in enumerate(levels):
            if labels[i] != labels[j]:
                splits[d] += 1
                if str(d) not in witnesses:
                    witnesses[str(d)] = witness(
                        i, j, d, levels, edges, values, branches
                    )
                break

    # Each original can be toggled once or omitted, since edits commute and
    # square to the identity. This checks stability and minimal edit depth.
    for i, j in combinations(range(len(HISTORIES)), 2):
        expected = next(
            (
                mask.bit_count()
                for mask in sorted(range(len(HISTORIES)), key=int.bit_count)
                if values[i ^ mask] != values[j ^ mask]
            ),
            None,
        )
        actual = next(
            (d for d, labels in enumerate(levels) if labels[i] != labels[j]), None
        )
        if expected != actual:
            raise ArithmeticError("subset check failed")
    return {
        "counts": counts,
        "bits": [(n - 1).bit_length() for n in counts],
        "labels": levels,
        "pairs_split": splits,
        "witnesses": witnesses,
        "quotient": quotient(levels[-1], edges),
    }


def run():
    index = {z: i for i, z in enumerate(HISTORIES)}
    edges = [[index[edit(z, j)] for j in range(len(SOURCES))] for z in HISTORIES]
    modes = {}
    for mode in ("mean", "sign"):
        variants = {
            k: measure(mode, branches, edges) for k, branches in BRANCHES.items()
        }
        for x, y in (("before", "copy"), ("fresh", "both")):
            if variants[x]["labels"] != variants[y]["labels"]:
                raise ArithmeticError("a duplicate changed the partition")
        modes[mode] = variants
    return {
        "sources": SOURCES,
        "histories": HISTORIES,
        "branches": BRANCHES,
        "modes": modes,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, default=str, allow_nan=False))
