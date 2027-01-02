"""Learn hidden activation clauses using maximal uncovered configurations."""

import json
from itertools import combinations

U = range(32)
BITS = (1, 2, 4, 8, 16)
ORDER = sorted(U, key=lambda x: (-x.bit_count(), x))


def contains(x, y):
    return x & y == y


def antichains():
    for n in range(4):
        for group in combinations(U, n):
            if all(not contains(b, a) for a, b in combinations(group, 2)):
                yield group


def answer(terms, x):
    return any(contains(x, t) for t in terms)


def table(terms):
    return tuple(answer(terms, x) for x in U)


def learn(read):
    samples = {}
    terms = []

    def observe(x):
        if x not in samples:
            samples[x] = bool(read(x))
        return samples[x]

    for x in ORDER:
        if answer(terms, x) or any(
            not value and contains(z, x) for z, value in samples.items()
        ):
            continue
        if not observe(x):
            continue
        cur = x
        for i in BITS:
            if cur & i and observe(cur ^ i):
                cur ^= i
        terms.append(cur)
    return tuple(sorted(terms)), samples


def fixed(read, depth):
    return tuple(i for i in U if i.bit_count() <= depth and read(i))


def grade(truth, pred):
    a = table(pred)
    return [int(a == truth), sum(x != y for x, y in zip(truth, a))]


def study():
    results = {m: [0, 0, 0] for m in ("one", "check", "two", "search")}
    n = worst = 0
    for terms in antichains():
        truth = table(terms)
        read = truth.__getitem__
        one = fixed(read, 1)
        two = fixed(read, 2)
        hidden, log = learn(read)
        assert hidden == terms and all(truth[i] == y for i, y in log.items())
        miss = answer(one, 31) != truth[31]
        methods = {
            "one": (one, 6),
            "two": (two, 16),
            "search": (hidden, len(log)),
            "check": (two if miss else one, 7 + 10 * miss),
        }
        for key, (pred, cost) in methods.items():
            g = grade(truth, pred) + [cost]
            results[key] = [v + t for v, t in zip(results[key], g)]
        n += 1
        worst = max(worst, len(log))
    assert all(table((1,))[i] == table((1, 6))[i] for i in (0, *BITS, 31))
    assert table((1,))[6] != table((1, 6))[6]
    return {"n": n, "methods": results, "worst": worst}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
