"""MIZAR. Learn a reversible three-bit summary from separate noisy checks."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_spica as sp
import rtm_repair_memodaydory_umbra as u
import torch
from rtm_repair_memodaydory_antares import signed_totals

SIZES = (1024, 8192, 65536)
TASKS = tuple((1661001 + 10 * i + j, n) for i, n in enumerate(SIZES) for j in range(3))
# The sum of eight nonnegative terms is at most 64*65536. This margin
# exceeds 100 times the bound times eight FP64 epsilons.
MARGIN = 1e-6


def counts(seed, n):
    freq, rate = u.sample(seed, n)
    hits = (8 * freq * rate).round().long()
    if int(freq.sum()) != n or bool((hits > 8 * freq).any()):
        raise ArithmeticError("training mass")
    return freq, hits


def design():
    rows = list(sp.summaries(8, 3))
    if len(rows) != sp.count(8, 3):
        raise ArithmeticError("coverage")
    ids = torch.zeros(len(rows), 8, dtype=torch.long)
    for j, col in enumerate(torch.tensor(rows).T):
        ids ^= col[:, None] * ((torch.arange(8) >> j) & 1)[None, :]
    raw = torch.tensor([all(mask.bit_count() == 1 for mask in r) for r in rows])
    signs = torch.tensor(
        [[1 - 2 * ((i & j).bit_count() % 2) for j in range(8)] for i in range(8)],
        dtype=torch.long,
    )
    return rows, ids, raw, signs


def buckets(hist, ids, signs):
    pooled = torch.tensor(signed_totals(hist.tolist()), dtype=torch.long)[ids] @ signs
    if bool((pooled % 8 != 0).any()) or bool((pooled < 0).any()):
        raise ArithmeticError("invalid grouped mass")
    return pooled // 8


def exact_score(entries, hits):
    return sum((Q(h * h, k) for k, h in zip(entries, hits, strict=True) if k), Q(0))


def choose(approx, eligible, entries, hits):
    best = approx[eligible].max()
    shortlist = ((approx >= best - MARGIN) & eligible).nonzero().flatten().tolist()
    quality = [exact_score(entries[i].tolist(), hits[i].tolist()) for i in shortlist]
    winner = max(quality)
    return shortlist[quality.index(winner)], quality.count(winner)


def posterior(k, h):
    if not 0 <= h <= 8 * k:
        raise ValueError("invalid number of matches")
    p = (Q(h, 8) + 8 * Q(43, 50)) / (k + 8)
    return float(max(0, min(1, (50 * p - 37) / 12)))


def summarize(freq, hits, rows):
    groups = sp.group(list(zip(freq.tolist(), hits.tolist(), strict=True)), rows, 8)
    return {
        "masks": rows,
        "beliefs": [posterior(k, h) for k, h in groups],
        "counts": [k for k, _ in groups],
        "hits": [h for _, h in groups],
    }


def train(data, seed, n):
    rows, ids, raw, signs = data
    freq, hits = counts(seed, n)
    sizes = buckets(freq, ids, signs)
    successes = buckets(hits, ids, signs)
    # Subtracting the same squared global mean cannot change the winner.
    between = (successes.double().square() / sizes.clamp_min(1)).sum(1)
    methods = {}
    for name, eligible in (("learned", torch.ones_like(raw)), ("subset", raw)):
        ix, ties = choose(between, eligible, sizes, successes)
        row = summarize(freq, hits, rows[ix])
        if row["counts"] != sizes[ix].tolist() or row["hits"] != successes[ix].tolist():
            raise ArithmeticError("assignment")
        methods[name] = {**row, "ties": ties}
    methods["latest3"] = summarize(freq, hits, (1, 2, 4))
    methods["latest"] = summarize(freq, hits, (1,))
    return {"n": n, "seed": seed, "methods": methods}


if __name__ == "__main__":
    u.setup()
    data = design()
    print(
        json.dumps(
            [train(data, seed, n) for seed, n in TASKS], sort_keys=True, allow_nan=False
        )
    )
