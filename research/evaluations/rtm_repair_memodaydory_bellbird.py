"""BELLBIRD. Buy evidence once, then predict with or without a future report."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_fernbird as f

METHODS = {**f.OPTIONS, "identify": f.ACTIONS}
LENGTHS = (1, 4, 16, 64)
MISSING = (0, 1, 4)
INITIAL = tuple(product((0, 1), repeat=2))
DEN = 8 * 64**4


class Plan(NamedTuple):
    stats: tuple
    first: tuple | None = None
    second: tuple = ()


@cache
def no_report(p, w):
    hits = 0
    answers = []
    for x in f.INPUTS:
        rows = f.likelihood(p, (x, False))
        no, yes = (sum(v * l for v, l in zip(w, row, strict=True)) for row in rows)
        hits += max(no, yes)
        answers.append(int(yes > no))
    return hits, tuple(answers)


@cache
def stop(p, w, depth):
    # The FERNBIRD score vector has 256 units per query, times 64
    # for each unspent step. Append the hit mass with no Z available.
    return Plan((*f.terminal(p, w, depth), no_report(p, w)[0] * 64**depth))


def objective(plan, n, missing, kind):
    t = plan.stats
    if kind == "identify":
        return t[2]
    return n * ((4 - missing) * t[0] + missing * t[-1]) - 4 * t[1]


@cache
def replies(p, w, action):
    return tuple(f.update(p, w, action, i) for i in range(len(f.likelihood(p, action))))


def combine(w, depth, action, children):
    return Plan(
        f.combine(w, action, depth, [x.stats for x in children]),
        action,
        tuple(x.first for x in children),
    )


@cache
def forced(p, w, action):
    """Fixed second action, irrespective of the first intervention's result."""
    if action is None:
        return stop(p, w, 1)
    return combine(w, 1, action, [stop(p, v, 0) for v in replies(p, w, action)])


@cache
def search(p, w, depth, n, missing, kind):
    best = stop(p, w, depth)
    if depth == 0:
        return best
    for action in METHODS[kind]:
        branches = replies(p, w, action)
        if depth == 1:
            options = (forced(p, w, action),)
        elif kind == "fixed":
            options = (
                combine(w, depth, action, [forced(p, v, tail) for v in branches])
                for tail in (None, *f.ACTIONS)
            )
        else:
            options = (
                combine(
                    w,
                    depth,
                    action,
                    [search(p, v, 1, n, missing, kind) for v in branches],
                ),
            )
        for option in options:
            if objective(option, n, missing, kind) > objective(best, n, missing, kind):
                best = option
    return best


def name(action):
    return "-" if action is None else action[0] + ("YZ" if action[1] else "Y")


def describe(plan):
    text = name(plan.first)
    if plan.second and any(plan.second):
        text += ">" + ",".join(map(name, plan.second))
    return text


def paths(p, events, w, plan):
    if plan.first is None:
        yield events, w
        return
    for i, (v, tail) in enumerate(
        zip(replies(p, w, plan.first), plan.second, strict=True)
    ):
        seen = (*events, (plan.first, i))
        if tail is None:
            yield seen, v
        else:
            for j, u in enumerate(replies(p, v, tail)):
                yield (*seen, (tail, j)), u


@cache
def audit(p, events, w):
    """Replay an edit with fixed intervention records, including purchased Z."""
    memory = f.Memory(p)
    other = memory.set("other", ((f.BASE, 0),))
    old = memory.set("tool", events)
    new = memory.correct("tool")
    undo = memory.correct("tool")
    again = memory.correct("tool")
    if (
        old[1] != f.normalize(w)
        or old != undo
        or new != again
        or new[0][1:] != events[1:]
        or memory.tools["other"] != other
    ):
        raise ArithmeticError("edit restoration failed")
    for record in (old, new, undo, again):
        direct = f.direct(p, record[0])
        if (
            record[1] != direct
            or record[2] != f.predict(p, direct)[1]
            or no_report(p, record[1]) != no_report(p, direct)
        ):
            raise ArithmeticError("likelihood product mismatch")
    # Only the old history generates the paired query. The same X and Z
    # are evaluated under both beliefs. No fresh evidence enters memory.
    changes = [int(a != b) for a, b in zip(old[2], new[2], strict=True)]
    missing = [
        int(a != b)
        for a, b in zip(no_report(p, old[1])[1], no_report(p, new[1])[1], strict=True)
    ]
    mass = 0
    for i, x in enumerate(f.INPUTS):
        rows = f.likelihood(p, (x, True))
        for z in (0, 1):
            if changes[2 * i + z]:
                mass += sum(
                    v * (a + b) for v, a, b in zip(w, rows[z], rows[z + 2], strict=True)
                )
    return sum(changes), sum(missing), mass, 64 * sum(w) * sum(missing)


def metrics(stats, den, n, m):
    t = dict(zip((*f.METRICS, "noZ"), (Q(x, den) for x in stats), strict=True))
    t["withZ"] = t.pop("hits")
    t["hits"] = ((4 - m) * t["withZ"] + m * t["noZ"]) / 4
    t["net"] = t["hits"] - t["cost"] / n
    return t


def evaluate(p, n, m, kind):
    rows = []
    decisions = []
    count = one = two = total = with_z = without_z = qz = qn = 0
    audited = 0
    for first, second in INITIAL:
        events = ((f.BASE, first), (f.BASE, second))
        w = f.update(p, f.update(p, f.PRIOR, *events[0]), *events[1])
        plan = search(p, w, 2, n, m, kind)
        decisions.append(describe(plan))
        rows.append(plan.stats)
        for history, end in paths(p, events, w, plan):
            if not sum(end):
                continue
            scale = 64 ** (4 - len(history))
            mass = sum(end) * scale
            total += mass
            count += 1
            one += mass * (len(history) > 2)
            two += mass * (len(history) > 3)
            cz, cn, az, an = audit(p, history, end)
            audited += mass
            with_z += cz
            without_z += cn
            qz += az * scale
            qn += an * scale
    if total != DEN:
        raise ArithmeticError("incomplete action tree")
    return {
        **metrics(map(sum, zip(*rows, strict=True)), 256 * DEN, n, m),
        "policy": decisions,
        "first": Q(one, DEN),
        "second": Q(two, DEN),
        "edit": {
            "leaves": count,
            "verified": audited == DEN,
            "withZFlips": with_z,
            "noZFlips": without_z,
            "withZProbability": Q(qz, 256 * DEN),
            "noZProbability": Q(qn, 256 * DEN),
        },
    }


def condition(p, n, m):
    arms = {k: evaluate(p, n, m, k) for k in METHODS}
    oracle = [stop(p, tuple(int(i == j) for i in range(8)), 0).stats for j in range(8)]
    arms["oracle"] = metrics(map(sum, zip(*oracle, strict=True)), 256 * 8, n, m)
    best = arms["adaptive"]
    if arms["oracle"]["net"] < best["net"] or any(
        best["net"] < arms[k]["net"]
        or arms["identify"]["hypothesis"] < arms[k]["hypothesis"]
        for k in METHODS
    ):
        raise ArithmeticError("policy bound failed")
    delta = {k: best["net"] - v["net"] for k, v in arms.items() if k != "adaptive"}
    return {
        "p": Q(p, 8),
        "questions": n,
        "missing": Q(m, 4),
        "arms": arms,
        "netDelta": delta,
    }


def study():
    rows = [condition(p, n, m) for p, n, m in product((1, 2, 3), LENGTHS, MISSING)]
    comparison = {}
    for k in rows[0]["netDelta"]:
        scores = [r["netDelta"][k] for r in rows]
        comparison[k] = {
            "better": sum(v > 0 for v in scores),
            "equal": scores.count(0),
            "worse": sum(v < 0 for v in scores),
            "min": min(scores),
            "max": max(scores),
        }
    return {
        "summary": {
            "conditions": len(rows),
            "adaptiveVs": comparison,
            "adaptiveFirst": sum(r["arms"]["adaptive"]["first"] > 0 for r in rows),
            "adaptiveSecond": sum(r["arms"]["adaptive"]["second"] > 0 for r in rows),
            "differentFromIdentification": sum(
                r["arms"]["adaptive"]["policy"] != r["arms"]["identify"]["policy"]
                for r in rows
            ),
            "adaptiveEditChanges": {
                key: sum(r["arms"]["adaptive"]["edit"][key] > 0 for r in rows)
                for key in ("withZFlips", "noZFlips")
            },
            "differentFirstAction": {
                k: sum(
                    any(
                        a.split(">")[0] != b.split(">")[0]
                        for a, b in zip(
                            r["arms"]["adaptive"]["policy"],
                            r["arms"][k]["policy"],
                            strict=True,
                        )
                    )
                    for r in rows
                )
                for k in ("fixed", "identify")
            },
            "restoreAndProductChecked": all(
                r["arms"][k]["edit"]["verified"] for r in rows for k in METHODS
            ),
        },
        "rows": rows,
        "note": "Policies follow initial Y=00,01,10,11. '-' stops. After > entries are indexed by Y or 2Y+Z. Costs are total, net is per question. Flip counts cover 8 with-Z or 4 no-Z potential queries per terminal history. Flip probabilities use original history and query masses conditional on report availability.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
