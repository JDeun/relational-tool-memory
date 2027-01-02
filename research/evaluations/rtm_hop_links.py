"""Isolate task families, remove metadata, randomize options before exposing them."""

import json
import random
import sys
from collections import Counter

from rtm_hop_source import eligible, norm, pairs, path, read_sources


def signatures(r, m):
    s = set()
    for k, t in r["tools"].items():
        s.update(
            ("t:" + norm(t["name"]), "d:" + norm(t["description"]), "q:" + norm(k))
        )
    s.add("p:" + norm(m["previous_question"]))
    s.add("g:" + norm(r["domain"]))
    for i, j in path(r):
        s.add("o:" + norm(list(r["sub_task"].values())[i]))
    return s


def split(keys, tries=256):
    universe = {k: j for j, k in enumerate(sorted(set.union(*keys)))}
    labels = [sorted(universe[k] for k in g) for g in keys]
    roots = [next(k for k in g if k.startswith("p:")) for g in keys]
    best = None
    for t in range(tries):
        rng = random.Random(508101001 + t)
        buckets = [[], [], [], []]
        owners = [-1] * len(universe)
        idx = list(range(len(labels)))
        rng.shuffle(idx)
        for i in idx:
            taken = {owners[k] for k in labels[i]} - {-1}
            if len(taken) > 1:
                continue
            if taken:
                j = taken.pop()
            else:
                j = min(range(4), key=lambda x: (len(buckets[x]), x))
            buckets[j].append(i)
            for k in labels[i]:
                owners[k] = j

        def groups(bucket):
            return len({roots[i] for i in bucket})

        buckets.sort(key=groups)
        a, b, c, d = map(groups, buckets)
        score = (min(3 * a, 2 * c), a + b + c + d, sum(map(len, buckets)))
        if best is None or score > best[0]:
            best = (score, buckets)
    return best[1]


def allocate(records, upstream):
    items = [
        (r, m, signatures(r, m)) for r, m in pairs(records, upstream) if eligible(r, m)
    ]
    groups = split([s for _, _, s in items])
    seen = set()
    buckets = []
    for indices in groups:
        sig = set().union(*(items[i][2] for i in indices))
        assert sig.isdisjoint(seen)
        seen.update(sig)
        buckets.append(
            [(items[i][0], norm(items[i][1]["previous_question"])) for i in indices]
        )
    return buckets


def inventory(groups):
    reports = []
    for batch in groups:
        unique = set()
        types = Counter()
        for r, fam in batch:
            if fam not in unique:
                types[len(r["tools"])] += 1
            unique.add(fam)
        reports.append(
            {
                "n": len(batch),
                "families": len(unique),
                "domains": len({norm(r["domain"]) for r, _ in batch}),
                "tools": len(
                    {norm(t["name"]) for r, _ in batch for t in r["tools"].values()}
                ),
                "first_by_size": dict(types),
                "all_by_size": dict(Counter(len(r["tools"]) for r, _ in batch)),
            }
        )
    return reports


def view(tool, masked=False):
    return {
        "name": "" if masked else tool["name"],
        "description": tool["description"],
        "parameters": tool["parameters"],
    }


def expose(r, fam, rng):
    keys = list(r["sub_task"])
    out = []
    for i, j in path(r):
        origin = keys[i]
        # Order determined by name, then a label-independent shuffle.
        others = sorted(
            [k for k in keys if k != origin], key=lambda k: norm(r["tools"][k]["name"])
        )
        rng.shuffle(others)
        shown = {
            "question": r["question"],
            "producer": view(r["tools"][origin]),
            "observed": r["sub_task"][origin],
            "options": [view(r["tools"][k]) for k in others],
        }
        out.append((shown, others.index(keys[j]), fam))
    return out


def tasks(batch, seed):
    rng = random.Random(seed)
    return [expose(r, fam, rng) for r, fam in batch]


if __name__ == "__main__":
    data = read_sources(*sys.argv[1:])
    print(json.dumps(inventory(allocate(*data)), sort_keys=True, indent=2))
