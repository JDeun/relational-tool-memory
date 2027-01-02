"""Post-hoc executable-program extraction before generating fresh transfer cases."""

import hashlib
import json
import lzma
import random
from collections import Counter
from functools import cache
from math import exp
from pathlib import Path

from rtm_induce_lang import extend, program
from rtm_induce_tasks import ANCHORS, cases
from rtm_induce_vote import predict, weights

ROOT = Path("research/results/rtm-induce-503")


def select(rows, past, ledger):
    @cache
    def signature(c):
        if not c:
            return tuple(x for x, z in rows)
        return extend(c[-1], signature(c[:-1]), rows)

    rep = {signature(()): ()}
    active = {(): signature(())}
    for seq in ledger["attempts"]:
        c = tuple(seq)
        assert c[:-1] in active
        s = signature(c)
        old = rep.get(s)
        if old is not None:
            if len(old) <= len(c):
                continue
            del active[old]
        active[c] = s
        rep[s] = c
    signature.cache_clear()
    extra = ledger["check"]
    if extra is not None:
        extra = (extra[0], tuple(extra[1]))
    w = weights(list(active.values()), past, extra)
    if ledger["adjust"]:
        w = [a * exp(b) for a, b in zip(w, ledger["adjust"], strict=True)]
    requested = tuple(map(tuple, ledger["after"]))
    assert requested == predict(list(active.values()), w)
    ties = [
        (-v, len(c), c)
        for (c, s), v in zip(active.items(), w, strict=True)
        if s[-2:] == requested
    ]
    n, _, best = min(ties)
    return best, sum(t[0] == n for t in ties)


def extra_rows(gen, avoid):
    taken = set(avoid) | set(ANCHORS)
    rows = []
    for low, high, limit in ((1, 7, 6), (8, 16, 20)):
        count = 0
        while count < 32:
            item = tuple(
                tuple(gen.randint(-limit, limit) for _ in range(gen.randint(low, high)))
                for _ in range(2)
            )
            if item in taken:
                continue
            taken.add(item)
            rows.append(item)
            count += 1
    return tuple(rows)


def classify(code, truth, target_rows, extra, reference, ties):
    pair = all(program(code, q) == program(truth, q) for q in target_rows)
    observed = [program(code, x) == y for x, y in zip(extra, reference, strict=True)]
    complete = all(observed)
    assert code != truth or complete and pair
    return {
        "pair": pair,
        "same_code": code == truth,
        "short": all(observed[:32]),
        "long": all(observed[32:]),
        "all64": complete,
        "both": pair and complete,
        "lost": pair and not complete,
        "fresh_only": complete and not pair,
        "tied": ties > 1,
        "errors": len(observed) - sum(observed),
    }


def check(i):
    raw = (ROOT / ("first.json.xz", "second.json.xz")[i]).read_bytes()
    logs = json.loads(lzma.decompress(raw))["runs"]
    worlds = cases(i)
    selected = [
        {k: select(w.rows, w.clean, d) for k, d in e["events"][1].items()}
        for w, e in zip(worlds, logs, strict=True)
    ]
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    gen = random.Random(503103001 + 1000 * i)
    rows = []
    for w, choices in zip(worlds, selected, strict=True):
        examples = extra_rows(gen, w.rows)
        reference = [program(w.code, r) for r in examples]
        rows.append(
            {
                k: classify(c, w.code, w.rows[-2:], examples, reference, count)
                for k, (c, count) in choices.items()
            }
        )
    results = {}
    for mode in rows[0]:
        counts = Counter()
        for row in rows:
            counts.update(row[mode])
            base = row["memory"]["both"]
            alt = row[mode]["both"]
            counts["memory_gain"] += int(base and not alt)
            counts["memory_loss"] += int(alt and not base)
        results[mode] = dict(counts)
    assert results["memory"] == results["external"]
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "selection": digest,
        "cases": len(rows),
        "methods": results,
    }


if __name__ == "__main__":
    print(json.dumps([check(i) for i in (0, 1)], sort_keys=True, indent=2))
