"""DURUM. Freeze decisions from pair likelihoods, with optional subset protection."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_rice as r

LAWS = r.w.LAWS
SIZES = (8, 16, 32, 64, 128, 256)
BASE = r.policy((Q(1, 2),) * 3)
MODES = ("plain", "guard")


def pair_hits(law, a):
    scale = 2 * law[a % 3]
    return int(8 + (scale if a < 3 else 2 - scale))


def posterior(w):
    return tuple(
        Q(sum(x * t for x, t in zip(w, col, strict=True)), sum(w))
        for col in zip(*LAWS, strict=True)
    )


@cache
def values(i, decision):
    """Same denominator 2*DEN across all seven groups for a single context."""
    a, ids = decision
    terms = r.setup(*r.QUESTIONS[i])
    out = []
    for g in LAWS:
        arms = r.masses((2, *(int(2 * x) for x in g)), terms)
        hit = sum(row[y] for y, row in zip(ids, arms[a], strict=True))
        out.append(hit - (sum(arms[0][0]) // 64 if a else 0))
    return tuple(out)


def protected(w, delta):
    margins = [p * y for p, y in zip(w, delta, strict=True)]
    return sum(margins) > max(margins)


def decide(w):
    raw = r.policy(posterior(w))
    safe = list(BASE)
    for i, (before, after) in enumerate(zip(BASE, raw, strict=True)):
        if before == after:
            continue
        diff = [a - b for a, b in zip(values(i, after), values(i, before), strict=True)]
        if protected(w, diff):
            safe[i] = after
    return raw, tuple(safe)


def freeze():
    book = {BASE: 0}
    cases = []
    for n in SIZES:
        for a in range(6):
            pos = [pair_hits(g, a) for g in LAWS]
            tables = {key: [] for key in MODES}
            w = [(16 - x) ** n for x in pos]
            for j in range(n + 1):
                for key, rule in zip(MODES, decide(tuple(w)), strict=True):
                    code = book.setdefault(rule, len(book))
                    rows = tables[key]
                    if not rows or rows[-1][2] != code:
                        rows.append([j, j, code])
                    else:
                        rows[-1][1] = j
                if j < n:
                    w = [p // (16 - x) * x for p, x in zip(w, pos, strict=True)]
            cases.extend(
                {"mode": k, "n": n, "a": a, "segments": rows}
                for k, rows in tables.items()
            )
    return {"book": list(book), "cases": cases}


if __name__ == "__main__":
    print(json.dumps(freeze(), sort_keys=True, separators=(",", ":")))
