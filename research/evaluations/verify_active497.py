"""Audit every decision by enumerating the best reply per outcome partition.
No model, fitted policy, study answer function or environment simulator is imported.
"""

import hashlib
import json
import lzma
from collections import Counter, defaultdict
from itertools import product
from math import isfinite
from pathlib import Path

S = range(4)
COST = (0, 6, 6, 12)
METHODS = (
    "base",
    "mean",
    "inverse",
    "linear",
    "char",
    "nearest",
    "hidden",
    "internal",
    "direct",
)
GENERAL = "ABBABAAB"
ROOT = Path("research/results/rtm-active-read-497")


def key(item):
    # Analytic solution for the six constructed grammars.
    return [
        int(
            bool(
                {
                    "quote": s & 1,
                    "escape": s & 2,
                    "inline": item["tool"] == "shlex" and s & 1,
                    "both": s == 3,
                    "plain_yes": True,
                    "plain_no": False,
                }[item["family"]]
            )
            != item["reverse"]
        )
        for s in S
    ]


def weight(a, s, b):
    result = 1
    for mask in [1, 2]:
        for u in (a, b):
            result *= 1 if (s ^ u) & mask else 9
    return result


def measurement(action, s):
    return [0, 3 - (s & 1), 3 - (s >> 1), 6 - s][action]


def optimal(values, prior):
    # Max over all A/B answer maps, with cost in hundredths.
    best = None
    for a in S:
        outputs = sorted({measurement(a, s) for s in S})
        scores = []
        for bits in product([0, 1], repeat=len(outputs)):
            decisions = dict(zip(outputs, bits, strict=True))
            correct = sum(
                prior[s] for s in S if decisions[measurement(a, s)] == values[s]
            )
            scores.append(100 * correct - COST[a] * sum(prior))
        candidate = (max(scores), -a)
        if best is None or candidate > best:
            best = candidate
    return -best[1]


def predict(bits, ws):
    return int(sum(w * (2 * b - 1) for b, w in zip(bits, ws, strict=True)) >= 0)


def audit(bits, trace):
    assert len(trace) == 64
    for old, r in product(S, repeat=2):
        w = [weight(old, s, r) for s in S]
        a = optimal(bits, w)
        for s in S:
            idx = old * 16 + r * 4 + s
            z = measurement(a, s)
            after = [v if measurement(a, t) == z else 0 for t, v in enumerate(w)]
            assert trace[idx] == [a, z, predict(bits, w), predict(bits, after), after]


def tally(out, items):
    # Each prompt has 40,000 total units of generative probability.
    for expected, row, opposite in items:
        for i, (a, _, before, after, _) in enumerate(row):
            old, r, s = i // 16, (i // 4) % 4, i % 4
            mass = weight(old, s, r)
            right = expected[s] == after
            initial = expected[s] == before
            anti = opposite[i][3]
            out.update(
                {
                    "n": mass,
                    "acc": right * mass,
                    "before": initial * mass,
                    "fixed": mass * (right and not initial),
                    "lost": mass * (initial and not right),
                    "paired": mass * (right and anti != after),
                    "consistent": mass * (anti != after),
                    "calls": mass * (a != 0),
                    "quote": mass * (a == 1),
                    "escape": mass * (a == 2),
                    "joint": mass * (a == 3),
                    "net100": mass * (100 * right - COST[a]),
                    "changed_n": mass * (s != old),
                    "changed": mass * (s != old and right),
                    "corrupt_n": mass * (s != r),
                    "corrupt": mass * (s != r and right),
                    "stable_n": mass * (s == old),
                    "stable": mass * (s == old and right),
                    "conflict_n": mass * (old != r),
                    "conflict": mass * (old != r and right),
                }
            )
    assert out["n"] == 40000 * len(items)
    assert out["acc"] == out["before"] + out["fixed"] - out["lost"]
    assert out["net100"] == 100 * out["acc"] - 6 * out["calls"] - 6 * out["joint"]
    assert out["paired"] <= out["acc"] and out["paired"] <= out["consistent"]
    return {
        k: round(out[k] / (out[k + "_n"] if k + "_n" in out else out["n"]), 9)
        for k in (
            "acc",
            "before",
            "fixed",
            "lost",
            "calls",
            "quote",
            "escape",
            "joint",
            "paired",
            "consistent",
            "changed",
            "corrupt",
            "stable",
            "conflict",
        )
    } | {"utility": round(out["net100"] / (100 * out["n"]), 9), "n_prompts": len(items)}


def aggregate(items):
    result = {
        m: tally(Counter(), [(key(item), row[m], opp[m]) for item, row, opp in items])
        for m in METHODS
    }
    bound = result["direct"]["utility"]
    assert all(u["utility"] <= bound for u in result.values())
    return result


def passes(scores):
    r = scores["internal"]
    return (
        r["acc"] > r["before"]
        and r["utility"] > r["before"]
        and all(
            r[k] > scores[m][k] for m in ("linear", "mean") for k in ("acc", "utility")
        )
    )


def check(tag):
    blob = (ROOT / ("q" + tag + ".json.xz")).read_bytes()
    raw = json.loads(lzma.decompress(blob))
    assert raw["tag"] == tag and len(raw["tokens"]) == 152
    assert all(
        v == [[measurement(a, s) for s in S] for a in S] for v in raw["matrix"].values()
    )
    assert all(
        v == [[measurement(a, s) for a in [1, 2]] for s in S]
        for v in raw["ledger"].values()
    )
    support = raw["cases"][:48]
    held = raw["cases"][48:]
    assert len(raw["train"]) == len(support) == 48 and len(held) == 96
    assert len({r["line"] for r in support + held}) == 36
    assert len({r["line"] for r in held}) == 12
    assert {r["tool"] for r in support} == {"csv"}
    assert {r["lang"] for r in support} == {"en"}
    pairs = {}
    for item, row in zip(held, raw["rows"], strict=True):
        assert item["id"] == row["id"]
        assert set(row["scores"]) == set(row["records"]) == set(METHODS)
        assert row["scores"]["internal"] == row["scores"]["inverse"][::-1]
        assert all(len(set(row["scores"][k])) == 1 for k in ("mean", "base"))
        for name, v in row["scores"].items():
            assert len(v) == 4 and all(isfinite(x) for x in v)
            bits = [int(x >= 0) for x in v]
            if name == "direct":
                assert bits == key(item)
            audit(bits, row["records"][name])
        group = item["tool"], item["line"], item["lang"], item["reverse"]
        pairs[group] = (item, row["records"])
    assert len(pairs) == 96
    groups = defaultdict(list)
    for (tool, line, lang, rev), (item, records) in pairs.items():
        other, opp = pairs[tool, line, lang, not rev]
        assert key(other) == [1 - x for x in key(item)]
        split = item["id"].split("-")[0]
        for label in (
            "all",
            tool,
            lang,
            split,
            split + tool,
            split + lang,
            item["family"],
            tool + "_" + item["family"],
            "reversed" if rev else "standard",
        ):
            groups[label].append((item, records, opp))
    scores = {name: aggregate(rows) for name, rows in groups.items()}
    assert len(groups["s1"]) == len(groups["s2"]) == 48
    gen = raw["general"]
    assert len(gen) == len(GENERAL)
    controls = {
        name: {
            "hits": sum(
                (v >= 0) == (g == "A")
                for r, g in zip(gen, GENERAL, strict=True)
                for v in r[name]
            ),
            "flips_from_base": sum(
                (v >= 0) != (r["base"][0] >= 0) for r in gen for v in r[name]
            ),
        }
        for name in METHODS
        if name != "direct"
    }
    fit = {
        name: sum(
            (x >= 0) == gold
            for row, example in zip(raw["train"], support, strict=True)
            for x, gold in zip(row[name], key(example), strict=True)
        )
        for name in controls
    }
    truth = {
        name: sum(
            (x >= 0) == gold
            for row, example in zip(raw["rows"], held, strict=True)
            for x, gold in zip(row["scores"][name], key(example), strict=True)
        )
        for name in controls
    }
    return {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "slices": scores,
        "controls_of_32": controls,
        "known_train_of_192": fit,
        "known_test_of_384": truth,
        "keep": all(passes(scores[k]) for k in ("s1", "s2")),
        "tokens": sum(raw["tokens"][48:144]),
    }


if __name__ == "__main__":
    report = {tag: check(tag) for tag in ("06", "17")}
    for k, row in report["06"]["slices"].items():
        for method in ("char", "nearest", "direct"):
            assert row[method] == report["17"]["slices"][k][method]
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
