"""SNOWPARTRIDGE. Replay a fixed monitoring rule over each true change path."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_dwarfkingfisher as d


def histories(n):
    yield n, 1, Q(7, 8) ** (n - 1)
    for t in range(1, n):
        for s in (0, -1):
            yield t, s, Q(7, 8) ** (t - 1) / 16


def evaluate(plan, change, s):
    n = plan.n
    den = 256**n
    m = dict.fromkeys(
        (
            "checks",
            "before_checks",
            "correct",
            "errors_before",
            "errors_after",
            "early",
            "miss",
            "delay",
            "trust",
            "reverse",
            "ignore",
        ),
        0,
    )
    when = [0] * (n + 1)

    def node(t, p, b, weight, first, after):
        if t == n:
            when[first] += weight
            m["early"] += weight * (first < change)
            m["miss"] += weight * (change < n and after == n)
            m["delay"] += weight * (after - change)
            return
        state = 1 if t < change else s
        for y in d.Y:
            a = plan.policy[t, p, b, y]
            for z in d.Y if a else (0,):
                nxt, _, pred, q = d.branch(p, y, z)
                alert = 4 * q[0] <= sum(q)
                start = min(first, t) if alert else first
                post = min(after, t) if alert and t >= change else after
                # Independently expand chance nodes given the true state.
                x = [
                    (4 + 3 * state * e) * (2 + e * y) * (8 if not a else 4 + 3 * e * z)
                    for e in d.Y
                ]
                scale = weight * 256 ** (n - t - 1)
                mass = sum(x) * scale
                ok = x[int(pred > 0)] * scale
                m["checks"] += mass * a
                m["before_checks"] += mass * a * (t < change)
                m["correct"] += ok
                m["errors_before" if t < change else "errors_after"] += mass - ok
                m["trust"] += x[1] * scale
                m["reverse"] += x[0] * scale
                m["ignore"] += x[int(y > 0)] * scale
                node(t + 1, nxt, b - a, weight * sum(x), start, post)

    node(0, d.P, plan.budget, 1, n, n)
    assert (
        sum(when) == den
        and m["correct"] + m["errors_before"] + m["errors_after"] == den * n
    )
    return {
        "timing": [str(Q(v, den)) for v in when],
        **{key: str(Q(val, den)) for key, val in m.items()},
    }


def report(plan):
    rows = [
        {
            "change": t + 1 if t < plan.n else None,
            "state": s,
            "weight": str(w),
            **evaluate(plan, t, s),
        }
        for t, s, w in histories(plan.n)
    ]

    def combine(key, changed):
        seq = [r for r in rows if not changed or r["change"] is not None]
        return str(
            sum(Q(r["weight"]) * Q(r[key]) for r in seq)
            / sum(Q(r["weight"]) for r in seq)
        )

    pooled = {
        key: combine(key, key in ("miss", "delay"))
        for key in rows[0]
        if key not in ("timing", "change", "state", "weight")
    }
    assert Q(pooled["correct"]) == plan.correct and Q(pooled["checks"]) == plan.count
    return {"rows": rows, "overall": pooled}


def study():
    out = {str(i): report(d.Plan(i)) for i in (0, 1, 4)}
    out["periodic"] = report(d.Plan(schedule=(4, 8)))
    out["slower"] = sum(
        Q(p["delay"]) > Q(q["delay"])
        for p, q in zip(out["1"]["rows"], out["periodic"]["rows"], strict=True)
    )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
