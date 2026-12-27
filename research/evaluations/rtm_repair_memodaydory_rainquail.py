"""Can signals from other tool pairs teach the environmental change rate?"""

import json
from bisect import bisect_right
from collections import Counter
from functools import cache
from itertools import accumulate
from math import gcd, prod
from random import Random

import rtm_repair_memodaydory_mountainwren as f

SEEDS = range(45301001, 45301005)
N = (0, 1, 4, 16, 64)
K = range(4)


@cache
def table():
    logs = list(f.logs(("VN", "VN")))
    rows = [tuple(f.masses(log, k) for k in f.RATES) for log in logs]
    scales = [tuple(sum(t) for t in row) for row in rows]
    cdf = [list(accumulate(z[i] for z in scales)) for i in K]
    assert all(c[-1] == 8 * 16 * 32768**4 for c in cdf)
    likelihood = [tuple(a // gcd(*r) for a in r) for r in scales]
    return rows, likelihood, cdf


def sample(rng, cdf):
    return bisect_right(cdf, rng.randrange(cdf[-1]))


def fit(history):
    likelihood = table()[1]
    prior = (1, 1, 1, 1)
    for h in history:
        prior = tuple(x * y for x, y in zip(prior, likelihood[h], strict=True))
    assert prior == tuple(prod(likelihood[h][i] for h in history) for i in K)
    return prior


def predict(w, row):
    marg = f.plus([tuple(a * v for v in t) for a, t in zip(w, row, strict=True)])
    post = tuple(a * sum(t) for a, t in zip(w, row, strict=True))
    return f.decisions(marg), post


def grade(out, truth, k, ref, pred, post):
    singles, pair = pred
    ok = tuple(int(x == y) for x, y in zip(truth, singles, strict=True))
    baseline = tuple(int(x == y) for x, y in zip(truth, ref, strict=True))
    out["hits"] += sum(ok)
    out["n"] += 1
    out["pair"] += int(all(ok))
    out["joint"] += int(pair == truth)
    out["fix"] += sum(int(x > y) for x, y in zip(ok, baseline, strict=True))
    out["lost"] += sum(int(x < y) for x, y in zip(ok, baseline, strict=True))
    out["rate"] += int(max(K, key=post.__getitem__) == k)
    z = sum(post)
    out["brier"] += sum((p / z - int(j == k)) ** 2 for j, p in enumerate(post))


def records(rng, k):
    rows, _lik, cdfs = table()
    row = rows[sample(rng, cdfs[k])]
    truth = f.PAIRS[sample(rng, list(accumulate(row[k])))]
    histories = [[sample(rng, cdfs[t]) for _ in range(64)] for t in (k, 3 - k)]
    return row, truth, histories


def batch(rng, k, count):
    arms = {}
    for _ in range(count):
        row, truth, history = records(rng, k)
        ref = predict((1,) * 4, row)[0][0]
        options = {"known": tuple(int(i == k) for i in K), "base": (1,) * 4}
        for mode, story in zip(("same", "shift"), history, strict=True):
            for n in N[1:]:
                options[mode + str(n)] = fit(story[:n])
            options[mode + "last"] = fit(story[-4:])
        for name, w in options.items():
            grade(arms.setdefault(name, Counter()), truth, k, ref, *predict(w, row))
    return {"k": k, "arms": arms}


def study(seeds=SEEDS):
    out = []
    for seed in seeds:
        rng = Random(seed)
        out.append({"seed": seed, "rows": [batch(rng, k, 256) for k in K]})
    return out


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
