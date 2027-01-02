"""Rebuild causal prefixes, reconstruct rows and compare policy decisions blind to model code."""

import hashlib
import json
import lzma
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from verify_order498 import validate

ROOT = Path("research/results/rtm-migration-498")
RULES = "CDIS"
OBS = ("RPc", "RPd", "R!", "RPs")
MENU = {"start": "RBM", "retry": "RB", "renamed": "KMP"}
PLANS = ("direct", "pooled", "recent", "direct_wrong", "no_probe")
NAMES = (
    *PLANS,
    "copy",
    "internal",
    "external",
    "post",
    "linear",
    "base",
    "absent",
    "wrong",
)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def token_count(fragment):
    return sum("A" <= c <= "Z" for c in fragment)


def walk(db, mode, seq):
    assert db["preserved"] is True
    initial, expected, final = (db[k] for k in ("initial", "target", "final"))
    assert len(initial) == len(expected) == len(final) and 5 <= len(initial) <= 8
    assert all(len(x) == 2 for x in initial[:2]) and all(
        len(x) == 3 for x in initial[2:]
    )
    (old,) = [k for k, v in initial[:2] if v == 1]
    (new,) = [k for k, v in expected[:2] if v == 1]
    assert old != new
    # Rebuild every affected and unrelated row by executing the visible primitive tape.
    parent = dict(initial[:2])
    child = {i: [k, v] for i, k, v in initial[2:]}
    ids = [i for i, (k, _) in child.items() if k == old]
    assert len(ids) == len(initial) - 4 and 1 <= len(ids) <= 4
    target = sorted([[new, 1]] + [x for x in initial[:2] if x[0] != old]) + [
        [i, new if k == old else k, v] for i, k, v in initial[2:]
    ]
    assert target == expected
    done = False
    for action in seq:
        assert not done
        if action == "R!":
            assert mode == "I" and old in parent
        elif action == "R":
            assert mode != "I" and new not in parent
            parent[new] = parent.pop(old)
            if mode in "CS":
                for i in ids:
                    child[i][0] = new if mode == "C" else 0
        elif action == "M!":
            assert mode != "D" and new not in parent
        elif action == "M":
            assert new in parent or mode == "D"
            for i in ids:
                child[i][0] = new
        elif action == "B":
            assert old in parent and new not in parent
            parent[new] = parent[old]
        elif action == "X":
            assert all(k != old for k, _ in child.values())
            del parent[old]
        elif action.startswith("P"):
            assert action == {0: "Ps", old: "Pd", new: "Pc"}[child[ids[0]][0]]
        elif action in ("K", "K!"):
            done = all(k == 0 or k in parent for k, _ in child.values())
            assert done == (action == "K")
        else:
            raise ValueError(action)
    assert db["committed"] == done
    if done:
        assert db["restored"] is None
        assert final == sorted([[k, v] for k, v in parent.items()]) + sorted(
            [[i, k, v] for i, (k, v) in child.items()]
        )
    else:
        assert db["restored"] and final == initial
    assert db["success"] == (done and final == target)
    return db["success"]


def audit(row, m, lookup):
    _, p, h, budget, _, lang, modes = row["item"]
    t = row["tapes"][m]
    moves, results = t["moves"], t["db"]
    assert 1 <= len(results) <= 2
    left = budget
    sequences = [[] for _ in results]
    seen = []
    for (n, stage, rem, a, frag), value in zip(moves, t["values"], strict=True):
        assert (
            rem == left
            and rem > 0
            and n in MENU
            and a in MENU[n]
            and frag.startswith(a)
        )
        if m == "copy":
            assert a == "B" and n == "start"
        elif m not in PLANS:
            code, delta, logits = value
            assert all(len(v) == 24 for v in (code, delta))
            assert len(logits) == len(MENU[n]) and all(math.isfinite(x) for x in logits)
            assert MENU[n][logits.index(max(logits))] == a
        # Same history and same observable prefix must entail the same choices.
        # In particular no unannounced change indicator, hidden mode or row data.
        old = None if m in ("absent", "pooled", "base", "copy") else h
        key = m, p, old, lang, budget, tuple(seen), n, stage, rem
        check = (a, value if m != "base" else value[-1])
        assert lookup.setdefault(key, check) == check
        seen.append(frag)
        for c in frag:
            if c.isupper():
                sequences[stage].append(c)
            else:
                sequences[stage][-1] += c
        left -= token_count(frag)
        assert left >= 0
    assert left == 0 or (len(results) == 2 and results[1]["committed"])
    ok = [walk(db, modes[i], sequences[i]) for i, db in enumerate(results)]
    completed = len(ok) == 2 and all(ok)
    wrong = sum(db["committed"] and not db["success"] for db in results)
    trace = "".join(seen)
    return {
        "both": int(completed),
        "first": int(ok[0]),
        "second": int(len(ok) > 1 and ok[1]),
        "attempted_second": int(len(ok) > 1),
        "wrong": wrong,
        "wrong_cases": int(wrong > 0),
        "calls": budget - left,
        "inspections": trace.count("P"),
        "rollback": sum(not r["committed"] for r in results),
        "immediate": trace.count("R!"),
        "deferred": trace.count("K!"),
        "deferred_repairs": trace.count("K!MK"),
        "utility": 100 * int(completed) - 12 * wrong - budget + left,
    }


def metrics(items):
    out = {}
    for m in NAMES:
        acc = Counter()
        for _, score in items:
            acc.update(score[m])
        acc.update({"n": len(items)})
        out[m] = dict(acc)
    return out


def compare(items, a, b):
    counts = Counter()
    for row, stat in items:
        t = row["tapes"]
        u = t[a]
        v = t[b]
        counts.update(
            {
                "first_changed": int(u["moves"][0][3] != v["moves"][0][3]),
                "trace_changed": int(u["moves"] != v["moves"]),
                "database_changed": int(u["db"] != v["db"]),
                "won": int(stat[a]["both"] > stat[b]["both"]),
                "lost": int(stat[a]["both"] < stat[b]["both"]),
                "safer": int(stat[a]["wrong"] < stat[b]["wrong"]),
                "riskier": int(stat[a]["wrong"] > stat[b]["wrong"]),
            }
        )
    return dict(counts)


def passed(values):
    x = values["internal"]
    return all(
        x["both"] > values[m]["both"] and x["wrong"] <= values[m]["wrong"]
        for m in ("absent", "wrong", "linear", "post")
    )


def score(raw):
    assert len(raw["cases"]) == 512 and len(raw["calibration"]) == 768
    assert len(set(raw["channels"])) == 192 and len(raw["lengths"]) == 20
    assert Counter((p, old) for p, old, *_ in raw["calibration"]) == Counter(
        {(p, h): 48 for p, h in product(range(4), OBS)}
    )
    sets = defaultdict(list)
    lookup = {}
    configs = set()
    seeds = set()
    for row in raw["cases"]:
        i = row["rep"]
        seed, p, h, cap, shift, lang, pair = row["item"]
        assert seed not in seeds
        seeds.add(seed)
        configs.add((i, p, h, cap, shift, lang))
        assert set(pair) <= set(RULES) and len(pair) == 2
        t = row["tapes"]
        assert row["old"] == OBS[h] and set(t) == set(NAMES)
        assert row["recovery"] == [digest(t[m]) for m in ("wrong", "internal")] * 2
        validate(row, raw["calibration"])
        stat = {m: audit(row, m, lookup) for m in NAMES}
        assert not stat["no_probe"]["inspections"]
        assert stat["copy"]["both"] == int(cap >= 8)
        for j in [0, 1]:
            assert (
                len(
                    {
                        digest([d["initial"], d["target"]])
                        for tape in t.values()
                        for d in tape["db"][j : j + 1]
                    }
                )
                <= 1
            )
        reliable = "weak" if p & 1 else "reliable"
        regime = "shift" if shift else "stable"
        for label in (
            "all",
            f"rep{i}",
            f"rep{i}-{regime}",
            f"env{p}",
            f"cap{cap}",
            lang,
            regime,
            reliable,
            f"{reliable}-{regime}",
            "matched" if RULES[h] == pair[0] else "mismatched",
            "same" if pair[0] == pair[1] else "change",
        ):
            sets[label].append((row, stat))
    assert configs == set(
        product(range(2), range(4), range(4), range(5, 9), (False, True), ("en", "ko"))
    )
    groups = {k: metrics(v) for k, v in sets.items()}
    contrasts = {
        (a + "-" + b): compare(sets["all"], a, b)
        for a, b in [
            ("direct", "no_probe"),
            ("direct", "direct_wrong"),
            ("direct", "pooled"),
            ("internal", "absent"),
            ("internal", "wrong"),
            ("internal", "post"),
            ("internal", "linear"),
            ("internal", "direct"),
            ("internal", "external"),
        ]
    }
    gen = raw["general"]
    assert len(gen) == 32
    controls = {
        name: {
            "hits": sum(
                v[name] == "ABC".index("ACBBCABA"[j // 4]) for j, v in enumerate(gen)
            ),
            "changed": sum(v[name] != v["base"] for v in gen),
        }
        for name in gen[0]
    }
    train_calls = sum(
        1 if x == "R!" else 2 for row in raw["calibration"] for x in row[1:]
    )
    previous_calls = sum(1 if r["old"] == "R!" else 2 for r in raw["cases"])
    if not raw["audit"]["disagreements"]:
        assert not contrasts["internal-external"]["trace_changed"]
    return {
        "methods": groups,
        "vs": contrasts,
        "controls": controls,
        "audit": raw["audit"],
        "lengths": raw["lengths"],
        "model": raw["model"],
        "sqlite": raw["sqlite"],
        "support_size": raw["support_size"],
        "distinct_observable_prefixes": len(lookup),
        "historical_calls": previous_calls,
        "calibration_calls": train_calls,
        "keep": all(passed(groups[k]) for k in ("rep0", "rep1")),
        "excluded_one": [
            p
            for p in range(4)
            if passed(metrics([x for x in sets["all"] if x[0]["item"][1] != p]))
        ],
    }


def main():
    reports = {}
    reference = None
    for tag in ("06", "17"):
        data = (ROOT / f"q{tag}.json.xz").read_bytes()
        raw = json.loads(lzma.decompress(data))
        design = digest(
            [
                raw["calibration"],
                [
                    [
                        r["item"],
                        r["rep"],
                        r["old"],
                        [r["tapes"][m] for m in (*PLANS, "copy")],
                    ]
                    for r in raw["cases"]
                ],
            ]
        )
        if reference is not None:
            assert reference == design
        reference = design
        reports[tag] = score(raw) | {
            "sha256": hashlib.sha256(data).hexdigest(),
            "design_sha256": design,
        }
    return reports


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, sort_keys=True, separators=(",", ":")))
