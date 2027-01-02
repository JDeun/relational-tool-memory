"""PALEEYE. Transfer a frozen first-alarm policy without correcting its assumptions."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_barnowl as b
from rtm_repair_memodaydory_barnowl import d, g


def weight(s, e, y, z, rate=6, copy=False):
    first = (4 + 3 * s * e) * (4 + (rate - 4) * e * y)
    if not z:
        return first * 16
    second = 4 + 3 * z * e
    return first * (second + 8 * (y == z) if copy else 2 * second)


def emitted(p, y, z, copy):
    minus, plus = [
        [u * weight(s, e, y, z, 6, copy) for u, s in zip(p, d.S, strict=True)]
        for e in d.Y
    ]
    q = tuple(a + b for a, b in zip(minus, plus, strict=True))
    return q, sum(plus) - sum(minus)


def paths(policy, copy=False, rate=6, aware=False):
    records = []
    for change, status in [(8, 1), *product(range(1, 8), (0, -1))]:
        measures = dict.fromkeys(
            (
                "correct",
                "early",
                "miss",
                "delay",
                "checks",
                "precheck",
                "errors_before",
                "errors_after",
            ),
            0,
        )
        groups = {k: [0, 0, Q(0)] for k in ("skipped", "agree", "disagree")}

        def visit(
            path,
            p,
            mass,
            first,
            last,
            measures=measures,
            groups=groups,
            status=status,
            change=change,
        ):
            t = len(path)
            if t == 8:
                measures["early"] += mass * (first < change)
                measures["miss"] += mass * (last == 8 and change < 8)
                measures["delay"] += mass * (last - change)
                return
            for y in d.Y:
                ask = policy[path, y] if isinstance(policy, dict) else t + 1 in policy
                for z in d.Y if ask else (0,):
                    q, num = emitted(p, y, z, aware)
                    state = 1 if t < change else status
                    neg, pos = (weight(state, e, y, z, rate, copy) for e in d.Y)
                    m = mass * (neg + pos)
                    alert = 4 * q[0] <= sum(q)
                    scale = mass * 1024 ** (7 - t)
                    ok = scale * (pos if num > 0 else neg)
                    count = scale * (pos + neg)
                    measures["correct"] += ok
                    measures["checks"] += count * ask
                    measures["precheck"] += count * ask * (t < change)
                    measures["errors_before" if t < change else "errors_after"] += (
                        count - ok
                    )
                    if copy:
                        slot = groups[
                            "skipped" if not z else ("agree" if z == y else "disagree")
                        ]
                        slot[0] += count
                        slot[1] += ok
                        mu = Q(num, sum(q))
                        slot[2] += count * round(
                            (neg * (1 + mu) ** 2 + pos * (1 - mu) ** 2) / (neg + pos),
                            14,
                        )
                    visit(
                        path + ((y, z),),
                        g.transition(q),
                        m,
                        min(t, first) if alert else first,
                        min(t, last) if alert and t >= change else last,
                    )

        visit((), d.P, 1, 8, 8)
        den = 1024**8
        assert measures["checks"] == (2 if policy else 0) * den
        assert (
            measures["correct"] + measures["errors_before"] + measures["errors_after"]
            == 8 * den
        )
        row = {k: str(Q(v, den)) for k, v in measures.items()}
        if copy:
            for name, group in groups.items():
                for field, u in zip(("n", "hits", "loss"), group, strict=True):
                    row[name + "_" + field] = str(Q(u, den))
        records.append(row)
    return records


def aggregate(rows, haz, rev):
    masses = [(1 - haz) ** 7] + [
        (1 - haz) ** (t - 1) * haz * frac
        for t in range(1, 8)
        for frac in (1 - rev, rev)
    ]
    assert sum(masses) == 1
    return {
        k: str(
            sum(Q(row[k]) * m for row, m in zip(rows, masses, strict=True))
            / (1 - masses[0] if k in ("miss", "delay") else 1)
        )
        for k in rows[0]
    }


def compare(test):
    a = test["monitor"]
    return {
        "all": g.dominates(a, test["periodic"]),
        "accuracy": Q(a["correct"]) > Q(test["fixed"]["correct"]),
    }


def policies():
    return {"monitor": b.Stop((16, 8)).policy, "periodic": (4, 8), "fixed": (3, 4)}


def study():
    plans = policies()
    records = {}
    test = {}
    for label, rate, copy in (
        ("shift", 6, False),
        ("weak", 5, False),
        ("copy", 6, True),
    ):
        raw = {k: paths(v, copy, rate) for k, v in plans.items()}
        records[label] = raw
        for h, r in product((1, 4, 8), (1, 2, 3)) if label == "shift" else ((2, 2),):
            result = {k: aggregate(v, Q(h, 16), Q(r, 4)) for k, v in raw.items()}
            test[f"{label}-{h}-{r}"] = {**compare(result), "result": result}
    return {
        "records": records,
        "test": test,
        "passed": all(v["all"] and v["accuracy"] for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
