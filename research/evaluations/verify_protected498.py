"""Validate safe action constraints and paired worlds by primitive observations."""

import hashlib
import json
import lzma
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

from verify_migration498 import OBS, ROOT, digest, walk
from verify_order498 import _actions, _children, _priors, _values, next_child

METHODS = (
    "internal",
    "guard",
    "forget",
    "no_old",
    "base",
    "post",
    "direct",
    "safe",
    "reset",
)
DIRECT = ("safe", "reset", "direct")


def allowed(node):
    # With positive mass on every pair, S always survives a successful rename.
    return "MP" if node == "renamed" else _actions(node, True)


@lru_cache(maxsize=32768)
def constrained(rows, node, stage, left):
    values = []
    for a in allowed(node):
        reward, branches = _children(rows, node, stage, a)
        assert all(alive for part in branches.values() for _, _, alive in part)
        if left > 1:
            for (_, n, j), part in branches.items():
                if j < 2:
                    reward += max(constrained(tuple(part), n, j, left - 1))
        values.append(reward)
    return tuple(values)


def audit(tape, world, bank, method):
    _seed, p, old, budget, _shift, modes = world
    initial = bank[p, None if method == "no_old" else old]
    rows = initial
    left = budget
    node, stage = "start", 0
    seq = [[], []]
    blocks = 0
    for move, value in zip(tape["moves"], tape["values"], strict=True):
        assert move[:3] == [node, stage, left] and not node.startswith(".")
        if method in ("forget", "reset") and move[:2] == ["start", 1]:
            rows = initial
        a, frag = move[3:]
        menu = _actions(node, True)
        filtered = method not in ("direct", "internal")
        masked = allowed(node) if filtered else menu
        if node == "renamed":
            assert any(pair[stage] == "S" for pair, _, _ in rows)
        if method in DIRECT:
            q = (
                constrained(rows, node, stage, left)
                if filtered
                else _values(rows, node, stage, left, True)
            )
            assert tuple(value) == q
            assert a == masked[q.index(max(q))]
        else:
            scores = value[-1]
            assert len(scores) == len(menu)
            assert a == max(masked, key=lambda c: scores[menu.index(c)])
            blocks += int(a != menu[scores.index(max(scores))])
        parts = re.findall("[A-Z][!cds]?", frag)
        assert "".join(parts) == frag and parts
        for j, token in enumerate(parts):
            chosen = a if not j else node[1]
            assert left > 0 and (not j or node.startswith("."))
            _, branches = _children(rows, node, stage, chosen)
            seq[stage].append(token)
            (_, node, stage), out = next_child(branches, token)
            rows = tuple(out)
            left -= 1
    assert left == 0 or stage == 2
    assert len(tape["db"]) == 1 + bool(seq[1])
    ok = [walk(db, modes[i], seq[i]) for i, db in enumerate(tape["db"])]
    wrong = sum(int(d["committed"] and not d["success"]) for d in tape["db"])
    if method not in ("direct", "internal"):
        assert not wrong
        assert budget != 5 or sum(ok) < 2
    return {
        "both": int(sum(ok) == 2),
        "first": int(ok[0]),
        "second": int(len(ok) == 2 and ok[1]),
        "calls": budget - left,
        "wrong": wrong,
        "prevented_choice": blocks,
        "inspections": sum(t.startswith("P") for s in seq for t in s),
    }


def total(rows):
    result = {}
    for m in METHODS:
        n = len(rows)
        counts = Counter()
        for pair, stats in rows:
            a, b = (stats[k][m] for k in ("en", "ko"))
            x, y = (pair[k][m] for k in ("en", "ko"))
            for k, r in (("en", a), ("ko", b)):
                counts.update({k + "_" + name: value for name, value in r.items()})
            counts.update(
                {
                    "paired": a["both"] * b["both"],
                    "agree": int(a["both"] == b["both"]),
                    "first_choice_diff": int(x["moves"][0][3] != y["moves"][0][3]),
                    "db_diff": int(x["db"] != y["db"]),
                    "trace_diff": int(x["moves"] != y["moves"]),
                }
            )
        result[m] = {"n": n, **counts}
    return result


def compare(rows, method, baseline, lang):
    wins = losses = changed = state = 0
    for pair, stats in rows:
        a, b = (pair[lang][k] for k in (method, baseline))
        av, bv = (stats[lang][k]["both"] for k in (method, baseline))
        wins += int(av > bv)
        losses += int(av < bv)
        changed += int(a["moves"] != b["moves"])
        state += int(a["db"] != b["db"])
    return {"wins": wins, "losses": losses, "paths": changed, "state": state}


def assess(tag):
    packed = (ROOT / f"protected{tag}.json.xz").read_bytes()
    raw = json.loads(lzma.decompress(packed))
    bank = _priors(tuple(map(tuple, raw["log"])))
    assert len(raw["log"]) == 768 and len(raw["cases"]) == 256
    sets = defaultdict(list)
    configs = set()
    check = []
    for c in raw["cases"]:
        rep, world, pair = c["rep"], c["world"], c["pair"]
        seed, p, h, cap, shift, _ = world
        assert seed == (494601001, 494701001)[rep] + 3 * (
            32 * p + 8 * OBS.index(h) + 2 * (cap - 5) + int(shift)
        )
        configs.add((rep, p, h, cap, shift))
        stats = {}
        for lang in ("en", "ko"):
            tapes = pair[lang]
            assert set(tapes) == set(METHODS)
            stats[lang] = {m: audit(tapes[m], world, bank, m) for m in METHODS}
            # The two evidence-removal controls must see exactly the same first transaction.
            for a, b in (("safe", "reset"), ("guard", "forget")):
                assert tapes[a]["db"][0] == tapes[b]["db"][0]
                assert [z for z in tapes[a]["moves"] if z[1] == 0] == [
                    z for z in tapes[b]["moves"] if z[1] == 0
                ]
            assert tapes["guard"]["values"][0] == tapes["internal"]["values"][0]
        for m in DIRECT:
            assert pair["en"][m] == pair["ko"][m]
        for j in (0, 1):
            assert (
                len(
                    {
                        digest([d["initial"], d["target"]])
                        for t in pair.values()
                        for r in t.values()
                        for d in r["db"][j : j + 1]
                    }
                )
                <= 1
            )
        check.append([world, [pair["en"][m] for m in DIRECT]])
        for label in (
            "all",
            f"rep{rep}",
            f"cap{cap}",
            "shift" if shift else "stable",
            f"profile{p}",
        ):
            sets[label].append((pair, stats))
    assert configs == set(product(range(2), range(4), OBS, range(5, 9), (True, False)))
    results = {name: total(rows) for name, rows in sets.items()}
    vs = {
        a + "-" + b: {lang: compare(sets["all"], a, b, lang) for lang in ("en", "ko")}
        for a, b in [
            ("guard", "internal"),
            ("guard", "forget"),
            ("guard", "no_old"),
            ("safe", "reset"),
            ("guard", "safe"),
            ("safe", "direct"),
            ("guard", "post"),
        ]
    }
    return {
        "groups": results,
        "differences": vs,
        "sha256": hashlib.sha256(packed).hexdigest(),
        "design": digest([raw["log"], check]),
        "audit": raw["audit"],
        "support_size": raw["support_size"],
        "keep": all(
            results[k]["guard"]["paired"] >= results[k]["internal"]["paired"]
            for k in ("rep0", "rep1")
        ),
    }


if __name__ == "__main__":
    output = {k: assess(k) for k in ("06", "17")}
    assert output["06"]["design"] == output["17"]["design"]
    print(json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":")))
