"""SAMARIUM. Audit source edits with fresh reference outcomes held fixed."""

import json
import sys
from itertools import product
from pathlib import Path

import torch

SEEDS = (1723101, 1723102, 1723103)
VOTES = (-4, -2, 0, 2, 4)
GRID = tuple(product(VOTES, VOTES, (-2, -1, 1, 2)))
INDEX = {z: i for i, z in enumerate(GRID)}
FAMILIES = ("T0", "T1", "J")
SCOPE = ((0, 2), (1, 2), (0, 1, 3))
TOL = 1e-10


def resolve(z, fresh):
    h = sum(z[8:])
    return (sum(z[:4]), sum(z[4:8]), fresh if h == 0 else h), h == 0


def edit(z, i):
    return z[:i] + (-z[i],) + z[i + 1 :]


def transitions():
    groups = [[] for _ in FAMILIES]
    for z in product((-1, 1), repeat=10):
        for fresh in (-1, 1):
            start, first = resolve(z, fresh)
            for i in range(10):
                y = edit(z, i)
                end, last = resolve(y, fresh)
                if edit(y, i) != z:
                    raise ArithmeticError("history not restored")
                group = i // 4
                if any(start[j] != end[j] for j in range(3) if j != group):
                    raise ArithmeticError("unrelated sum changed")
                groups[group].append((INDEX[start], INDEX[end], first, last))
    return [torch.tensor(g, dtype=torch.long).unbind(1) for g in groups]


def compare(values, scope, a, b):
    diff = (values[a] - values[b]).abs()
    scores = diff > TOL
    bits = (values[a] >= 0) != (values[b] >= 0)

    def stats(columns):
        s = scores[:, columns]
        d = bits[:, columns]
        return {
            "cells": s.numel(),
            "score": int(s.sum()),
            "bits": int(d.sum()),
            "any_score": int(s.any(1).sum()),
            "any_bits": int(d.any(1).sum()),
            "max_abs": float(diff[:, columns].max()),
        }

    return {
        "inside": stats(list(scope)),
        "outside": stats([q for q in range(4) if q not in scope]),
        "score_by_q": scores.sum(0).tolist(),
        "bits_by_q": bits.sum(0).tolist(),
    }


def audit(literal, direct, groups):
    if literal.shape != (len(GRID), 4) or direct.shape != literal.shape:
        raise ValueError("unexpected cache")
    err = float((literal - direct).abs().max())
    if not err <= TOL or not torch.equal(literal >= 0, direct >= 0):
        raise ArithmeticError("direct read mismatch")
    results = {}
    for name, scope, (a, b, before, after) in zip(FAMILIES, SCOPE, groups, strict=True):
        ref = compare(literal, scope, a, b)
        check = compare(direct, scope, a, b)
        if any(ref[k] != check[k] for k in ("score_by_q", "bits_by_q")):
            raise ArithmeticError("direct change mismatch")
        results[name] = {
            "edits": len(a),
            "open": int((before < after).sum()),
            "close": int((before > after).sum()),
            "query_scope": scope,
            **ref,
        }
    return {"max_abs": err, "families": results}


def costs(key):
    # Logical persistent writes and dense coefficient products, not peak
    # allocated memory. For split, a query reads a single 24-element matrix.
    split = key == "split"
    return {
        "stored_elements": 96 if split else 24,
        "stored_fp64_bytes": 768 if split else 192,
        "read_elements": 24,
        "initial_products": 96 if split else 144,
        "edit_products_upper": {
            k: 24 * (len(scope) if split else 3)
            for k, scope in zip(FAMILIES, SCOPE, strict=True)
        },
    }


@torch.no_grad()
def run(models):
    import rtm_repair_memodaydory_ruthenium as r

    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("unexpected training seeds")
    r.t.setup()
    groups = transitions()
    totals = torch.tensor(GRID, dtype=r.DT)
    reports = []
    for m in models:
        stack = r.t.make(m["seed"])
        paths = {}
        for key in ("site0", "split"):
            w = torch.tensor(m["weights"][key], dtype=r.DT)
            result = {"costs": costs(key)}
            for name, filled in (("natural", False), ("filled", True)):
                literal = r.infer(
                    stack, key, totals.clone(), w, filled=filled, direct=False
                )
                direct = r.infer(
                    stack, key, totals.clone(), w, filled=filled, direct=True
                )
                result[name] = audit(literal, direct, groups)
            paths[key] = result
        reports.append(
            {
                "seed": m["seed"],
                "histories": 1024,
                "fresh": 2,
                "cache": len(GRID),
                "tol": TOL,
                "paths": paths,
            }
        )
    return reports


if __name__ == "__main__":
    models = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(run(models), sort_keys=True, allow_nan=False))
