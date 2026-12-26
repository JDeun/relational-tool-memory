"""GODWIT. Coupling an entire path can save more than coupling each draw."""

import json
from fractions import Fraction as Q
from itertools import pairwise, product

P = (Q(3, 4), Q(1, 4))
QROOT = P[::-1]
A = (Q(1, 6), Q(2, 6), Q(3, 6))
OLD = (A, A[::-1])
NEW = OLD[::-1]
METHODS = ("cdf", "local", "path")


def edges(p):
    if not p or min(p) < 0 or sum(p) != 1:
        raise ValueError("expected a probability vector")
    out = [Q(0)]
    for x in p:
        out.append(out[-1] + x)
    return out


def draw(p, u):
    if not 0 <= u < 1:
        raise ValueError("uniform outside [0, 1)")
    for i, (a, b) in enumerate(pairwise(edges(p))):
        if a <= u < b:
            return i, Q(u - a, b - a)
    raise ArithmeticError("incomplete partition")


def overlap(p, q):
    return sum(min(x, y) for x, y in zip(p, q, strict=True))


def move(p, q, i, v):
    """v is uniform conditional on the old choice i."""
    if not 0 <= v < 1 or p[i] <= 0:
        raise ValueError("invalid old draw")
    if v * p[i] < q[i]:
        return i
    extra = [max(b - a, 0) for a, b in zip(p, q, strict=True)]
    # Split the rejected tail according to the positive residual of q.
    u = Q(v * p[i] - q[i], p[i] - q[i])
    return draw([Q(x, sum(extra)) for x in extra], u)[0]


def leaves(root, child):
    return tuple(x * y for x, row in zip(root, child, strict=True) for y in row)


def replay(root, child, new_root, new_child, u, v):
    i, r = draw(root, u)
    j, s = draw(child[i], v)
    width = len(child[0])
    original = i * width + j
    c = draw(new_root, u)[0]
    d = draw(new_child[c], v)[0]
    a = move(root, new_root, i, r)
    # After a root split, simply sample from the corrected child.
    b = move(child[i], new_child[i], j, s) if i == a else draw(new_child[a], v)[0]
    # r remains uniform even after conditioning on j, which depends on v.
    z = move(leaves(root, child), leaves(new_root, new_child), original, r)
    return original, {"cdf": c * width + d, "local": a * width + b, "path": z}


def limits(p, q, i):
    """Breaks of move() in relative coordinates, including both endpoints."""
    if p[i] <= q[i]:
        return {Q(0), Q(1)}
    excess = [max(b - a, 0) for a, b in zip(p, q, strict=True)]
    out = {Q(0)}
    for t in edges([Q(x, sum(excess)) for x in excess]):
        out.add(Q(q[i] + t * (p[i] - q[i]), p[i]))
    return out


def breaks(p, q):
    points = set(edges(p) + edges(q))
    for i, left in enumerate(edges(p)[:-1]):
        points.update(left + p[i] * x for x in limits(p, q, i))
    return points


def intervals(root, child, new_root, new_child):
    u = breaks(root, new_root)
    v = set()
    p, q = leaves(root, child), leaves(new_root, new_child)
    width = len(child[0])
    for i, left in enumerate(edges(root)[:-1]):
        v.update(breaks(child[i], new_child[i]))
        for j in range(width):
            # The global coupling uses the original root's relative position.
            u.update(left + root[i] * x for x in limits(p, q, i * width + j))
    return product(pairwise(sorted(u)), pairwise(sorted(v)))


def maximal(p, q, i, j):
    shared = min(p[i], q[i]) if i == j else Q(0)
    residual = 1 - overlap(p, q)
    if not residual:
        return shared
    return shared + Q(max(p[i] - q[i], 0) * max(q[j] - p[j], 0), residual)


def audit(root, child, new_root, new_child):
    p, q = leaves(root, child), leaves(new_root, new_child)
    width = len(child[0])
    paths = range(len(p))
    mass = {name: [[Q(0) for _ in paths] for _ in paths] for name in METHODS}
    diff = dict.fromkeys(METHODS, Q(0))
    cells = 0
    for (u0, u1), (v0, v1) in intervals(root, child, new_root, new_child):
        u, v = (u0 + u1) / 2, (v0 + v1) / 2
        prior, result = replay(root, child, new_root, new_child, u, v)
        # Check the half-open boundaries and reapply from the original source.
        if replay(root, child, new_root, new_child, u0, v0) != (prior, result):
            raise ArithmeticError("incorrect boundary convention")
        old, undo = replay(root, child, root, child, u, v)
        if old != prior or any(x != prior for x in undo.values()):
            raise ArithmeticError("withdrawal failed")
        if replay(root, child, new_root, new_child, u, v) != (prior, result):
            raise ArithmeticError("reapplication failed")
        size = (u1 - u0) * (v1 - v0)
        cells += 1
        for name, index in result.items():
            mass[name][prior][index] += size
            diff[name] += size * (index != result["cdf"])
    summary = {}
    for name, table in mass.items():
        if tuple(map(sum, table)) != p or tuple(map(sum, zip(*table))) != q:
            raise ArithmeticError("incorrect path marginal")
        first = [Q(0)] * 3
        for x, y in product(paths, repeat=2):
            i, j = divmod(x, width)
            k, t = divmod(y, width)
            first[0 if i != k else 1 if j != t else 2] += table[x][y]
            if name == "path" and table[x][y] != maximal(p, q, x, y):
                raise ArithmeticError("incorrect global residual coupling")
            if name == "local" and i == k:
                target = min(root[i], new_root[i]) * maximal(
                    child[i], new_child[i], j, t
                )
                if table[x][y] != target:
                    raise ArithmeticError("incorrect conditional coupling")
        summary[name] = {
            "split_root": first[0],
            "split_response": first[1],
            "equal": first[2],
            "generated": 2 * first[0] + first[1],
            "different_from_cdf": diff[name],
        }
    tv = sum(abs(a - b) for a, b in zip(p, q, strict=True)) / 2
    if summary["path"]["equal"] != 1 - tv:
        raise ArithmeticError("path bound not attained")
    return {
        "cells_restored": cells,
        "original": p,
        "corrected": q,
        "tv": tv,
        "methods": summary,
        "joint": mass,
    }


def costs(root, new_root, width):
    # Count probability entries, excluding temporary arithmetic and uniforms.
    # Re-query old distributions as needed, with no cross-correction cache.
    n = len(root)
    leaves_per_law = n * width
    return {
        "common_initial_law_queries": 2,
        "common_saved_uniforms": 2,
        "cdf": {"old_queries": 0, "new_queries": 2, "entries": max(n, width)},
        "local": {
            "old_queries": 1 + overlap(root, new_root),
            "new_queries": 2,
            "entries": 2 * max(n, width),
        },
        "path": {
            "old_queries": 1 + n,
            "new_queries": 1 + n,
            "entries": 2 * leaves_per_law,
        },
        "scope": "Queries count root or conditional distributions per correction. Entries are live input vectors for a draw or two prepared leaf tables, excluding scratch and the audit matrix.",
        "general_tree": "With B choices at each of L positions, explicit leaf tables have 2*B**L entries. Each law queries sum(B**t for t in range(L)) prefixes.",
    }


if __name__ == "__main__":
    report = audit(P, OLD, QROOT, NEW)
    report["work"] = costs(P, QROOT, len(A))
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), default=str))
